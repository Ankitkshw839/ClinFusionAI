# Empirical Audit of a Modular Chest Radiograph AI Pipeline: Architecture Parity, Retrieval Dynamics, and Downstream Cascading Errors Under Domain Shift

**Authors:** [AUTHOR INPUT REQUIRED: Author Names, e.g., Researcher 1, Researcher 2]  
**Affiliations:** [AUTHOR INPUT REQUIRED: Department, Institutional Affiliation, City, Country]  
**Corresponding Author:** [AUTHOR INPUT REQUIRED: Corresponding Author Name, Email, Institutional Address]  
**Target Venue:** Journal of Medical Systems / Computer Methods and Programs in Biomedicine / Applied AI (Scopus Q3 Tier)  
**Research Status:** Experimental Research Prototype (Not for Clinical Use)  

---

## Abstract

**Background:** Deep learning models for automated chest radiograph (CXR) interpretation are predominantly evaluated as closed-box classifiers on curated internal datasets, obscuring critical vulnerabilities related to source confounding, shortcut learning, and error propagation when combined with generative language models.  
**Objective:** To conduct a rigorous, multi-component empirical evaluation of an integrated CXR AI research pipeline—incorporating multi-class classification (Normal, Non-COVID Pneumonia, COVID-19), visual similarity retrieval, medical literature retrieval, and evidence-constrained Retrieval-Augmented Generation (RAG)—and to determine its performance boundaries, explainability concordance, and generalization under locked external validation.  
**Methods:** A multi-source cohort of 32,018 radiographs was reconstructed across four public repositories (Train: 21,676; Validation: 4,672; Internal Test: 4,828; Quarantined External: 842). Four deep architectures (ResNet50, DenseNet121, EfficientNet-B0, Swin-Tiny) were benchmarked across three random initialization seeds under aspect-preserving preprocessing. Downstream modules included FAISS-based visual retrieval (600 test queries against 6,000 gallery images), lexical (BM25) and dense (MiniLM) medical document retrieval across 24 clinical queries, and evidence-constrained LLM generation (Qwen2.5-1.5B) evaluated across 157 atomic propositions. Grad-CAM saliency maps were evaluated against 942 RSNA test images containing 1,513 radiologist-annotated pneumonia bounding boxes and subjected to cascading parameter-randomization sanity checks. External validation was conducted on a locked cohort of 842 images.  
**Results:** On the internal test cohort ($N=4,828$), Swin-Tiny achieved an aggregate macro-F1 of $80.42\% \pm 0.80\%$ and DenseNet121 achieved $79.72\% \pm 0.52\%$; the $+0.70\%$ mean difference was not statistically significant ($95\%\text{ CI: } [-2.46\%, +3.86\%]$, paired Student's $t$ $p = 0.4402$). DenseNet121 required $4\times$ fewer parameters (6.96M vs 27.52M) and significantly outperformed Swin-Tiny in visual radiograph retrieval (Precision@1: $69.17\%$ vs $61.67\%$, difference $+7.50\%$, $95\%\text{ CI: } [+3.83\%, +11.17\%]$, $p = 0.0008$). In medical retrieval, BM25 achieved superior mAP ($0.9361$ vs $0.8524$) on exact clinical headings. In generative reporting, evidence-constrained prompting reduced unsupported atomic claims to $13.04\%$ with $66.67\%$ abstention on unanswerable queries. However, Grad-CAM pointing game hit rates were only $26.11\%$ (Swin) and $22.19\%$ (DenseNet), with $>73\%$ of peaks falling outside radiologist annotations. Furthermore, upstream classification errors unconditionally propagated into downstream generative reports. Critically, external validation failed catastrophically: accuracy collapsed to $38.12\%$ for Swin-Tiny and $30.64\%$ for DenseNet121 (macro-F1: $32.64\%$ and $26.04\%$), driven by unmodeled domain shift, pediatric anatomical divergence, and perfect demographic-source confounding.  
**Conclusion:** While modular AI pipelines can successfully harmonize internal classification, visual retrieval, and evidence-grounded textual drafting, architectural complexity (vision transformers) does not guarantee superiority over efficient CNN baselines. The severe external validation collapse and downstream error-cascading risks demonstrate that multi-component CXR AI systems remain fragile research prototypes that are not ready for clinical deployment.  

**Keywords:** Chest radiography, Deep learning, DenseNet, Vision transformers, Content-based image retrieval, Retrieval-augmented generation, Explainability, Domain shift.

---

## 1. Introduction

Chest radiography represents the most widely utilized diagnostic imaging examination globally for evaluating acute cardiopulmonary conditions, including viral pneumonia, bacterial consolidation, and coronavirus disease 2019 (COVID-19) [1]. Over the past decade, deep learning models have achieved impressive diagnostic metrics on benchmark datasets, often matching or exceeding the nominal classification accuracy of board-certified radiologists on curated test splits [2]. 

However, translating these nominal successes into reliable clinical decision support has encountered profound methodological barriers. First, public medical imaging datasets frequently exhibit severe source-class confounding, wherein individual diagnostic categories are derived disproportionately from specific hospital repositories, scanning protocols, or patient demographics [3]. Consequently, convolutional neural networks (CNNs) and vision transformers frequently learn superficial shortcuts—such as institutional radiopaque letters, patient positioning markers, or edge cropping—rather than true pathophysiological alterations [4].

Second, conventional AI evaluations treat the classifier as an isolated oracle producing a scalar probability score. In real-world clinical workflow, radiologists require contextual evidence: visually similar historical reference cases, corroborating guideline evidence, and coherent explanatory reporting [5]. While recent advances in content-based medical image retrieval (CBMIR) and Retrieval-Augmented Generation (RAG) using Large Language Models (LLMs) offer promising avenues to assemble multimodal clinical summaries, their integration creates a dangerous failure mode: cascading error propagation. If an upstream computer-vision model misclassifies a radiograph, a naive downstream generative engine conditions directly on that erroneous label, retrieving matching literature and generating a fluent, evidence-supported clinical report describing pathologies that do not exist in the patient's radiograph.

Third, while vision transformers (ViTs) and hierarchical architectures such as Swin Transformer have demonstrated state-of-the-art results on natural images, their presumed superiority over compact, parameter-efficient CNNs (such as DenseNet121) remains insufficiently tested under rigorous, multi-seed statistical audits and identical data preprocessing pipelines [6].

To address these challenges, this study presents a rigorous empirical audit of ClinFusionAI, an integrated multi-component research pipeline. We benchmark four architectures (ResNet50, DenseNet121, EfficientNet-B0, Swin-Tiny) across three random seeds; evaluate visual similarity retrieval against a 6,000-image training gallery; evaluate lexical, dense, and hybrid literature retrieval across 24 clinical queries; assess atomic proposition grounding in generative reporting; verify Grad-CAM explainability against 942 RSNA test images (1,513 expert bounding boxes); and evaluate generalization on a locked external cohort of 842 images.

---

## 2. Related Work

### 2.1 Chest X-Ray Classification & Architecture Benchmarking
Automated CXR interpretation advanced rapidly with deep residual learning (ResNet) [7] and densely connected networks (DenseNet) [8]. DenseNet121 became the de facto standard backbone for thoracic radiography due to its feature-reuse mechanisms and compact parameter footprint [2]. More recently, vision transformers and hierarchical variants like Swin Transformer [9] introduced shifted window self-attention to capture long-range contextual dependencies. However, comparative studies frequently report contradictory findings due to inconsistent preprocessing, varying epoch budgets, and lack of multi-seed statistical testing.

### 2.2 Content-Based Medical Image Retrieval
Content-based retrieval in medical imaging seeks to retrieve visually and pathologically relevant historical cases to support comparative diagnosis [10]. Dense embeddings extracted from intermediate layers of deep classifiers are indexed using vector similarity libraries such as FAISS [11]. While retrieval performance depends heavily on the geometry of the embedding space, few studies have directly compared how convolutional versus transformer representations behave in CXR retrieval under strict patient-leakage controls.

### 2.3 Medical Information Retrieval and RAG
Retrieval-Augmented Generation (RAG) combines external document retrieval with autoregressive language generation to anchor LLM responses in verifiable factual sources [12]. In clinical domains, RAG has been explored to reduce parametric hallucinations by injecting authoritative guidelines from sources such as the CDC, WHO, and NIH. Traditional lexical search (BM25) [13] remains highly effective for exact medical terminology, while dense bi-encoders capture semantic paraphrasing. The trade-offs between lexical, dense, and reciprocal rank fusion (RRF) hybrid methods within clinical CXR reporting require systematic quantification.

### 2.4 Explainability, Saliency Maps, and Sanity Checks
Gradient-weighted Class Activation Mapping (Grad-CAM) [14] is widely used to visualize spatial regions influencing neural network decisions. However, Adebayo et al. [15] demonstrated that many popular saliency methods act as independent edge detectors, insensitive to learned network parameters or true labels. Systematic evaluation of Grad-CAM against radiologist-annotated pathology bounding boxes and parameter-randomization sanity checks is essential to establish whether visual heatmaps reflect genuine localization.

### 2.5 Domain Shift and External Generalization
Medical imaging models notoriously suffer performance drops when applied to external patient populations [3]. DeGrave et al. [4] demonstrated that COVID-19 classifiers frequently exploit site-specific artifacts. Evaluating models on truly independent external cohorts is critical to distinguish true diagnostic capability from dataset-specific memorization.

---

## 3. Materials and Methods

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

### 3.4 Image Preprocessing
Two standardized preprocessing arms were evaluated:
- **Arm 2 (Standard Baseline):** Single-channel grayscale conversion $\to$ 3-channel replication $\to$ aspect-preserving letterbox padding to square canvas (fill=0) $\to$ bicubic downsampling to $224 \times 224$ pixels $\to$ standard ImageNet channel normalization ($\mu=[0.485, 0.456, 0.406]$, $\sigma=[0.229, 0.224, 0.225]$).
- **Arm 4 (Compound Standardization):** 1st–99th empirical percentile intensity clipping $\to$ aspect-preserving letterbox $\to$ bicubic downsampling to $224 \times 224$ $\to$ Contrast Limited Adaptive Histogram Equalization (CLAHE, `clipLimit=2.0`, `tileGridSize=(8,8)`) $\to$ ImageNet channel normalization.

### 3.5 Classification Architectures
Four architectures representing distinct design paradigms were trained under identical hyperparameters:
1. **ResNet50:** Standard 50-layer residual network (23.51M parameters).
2. **DenseNet121:** Dense connectivity network with feature reuse (6.96M parameters).
3. **EfficientNet-B0:** Compound scaled mobile architecture (4.01M parameters).
4. **Swin-Tiny:** Hierarchical vision transformer using shifted windows (27.52M parameters).

Each architecture was trained across three random seeds ($42, 123, 456$) for a 5-epoch pilot budget using cross-entropy loss, AdamW optimizer ($\text{lr}=10^{-4}$), and cosine annealing. The best model weights were saved based on validation macro-F1.

### 3.6 Explainability and Localization Evaluation
Grad-CAM heatmaps were generated from the penultimate feature layer (DenseBlock4 for DenseNet121; Stage 4 layer norm for Swin-Tiny). Localization concordance was evaluated on $N = 942$ RSNA test images containing a total of 1,513 radiologist-annotated pneumonia bounding boxes [17]. For each image, all bounding boxes were merged into a single ground-truth region for metric computation. Metrics were computed at the image level (one observation per image):
- **Pointing Game Hit Rate:** Whether the maximum activation peak $(\arg\max_{(x,y)} \text{CAM})$ falls within the ground-truth bounding box.
- **Energy Mass Inside Box:** The proportion of total gradient attribution energy concentrated within the lesion rectangle: $\sum_{(x,y)\in\text{Box}} \text{CAM}(x,y) / \sum_{(x,y)} \text{CAM}(x,y)$.
- **Overlap Proxies:** Coarse IoU and Dice overlap calculated after thresholding the CAM at $\tau = 0.5$.

To verify model parameter sensitivity, DenseNet121 was subjected to the Adebayo cascading parameter randomization protocol across 30 deterministic radiographs, scrambling weights from the classifier head down through the convolutional blocks.

### 3.7 Visual Similarity Retrieval
A visual retrieval gallery was constructed exclusively from the 6,000 training radiographs. 600 internal test query images (200 Normal, 200 Pneumonia, 200 COVID-19) were evaluated using $L_2$-normalized penultimate feature embeddings (768-D for Swin-Tiny, 1024-D for DenseNet121, and a 256-D spatial intensity baseline) indexed via FAISS IndexFlatIP. Metrics evaluated include Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and truncated Mean Average Precision (mAP).

### 3.8 Medical Document Retrieval and Evidence-Constrained RAG
A medical knowledge base was constructed from authoritative public clinical guidelines (CDC, WHO, NIH, Radiology reference texts) comprising 24 discrete topic sections chunked into overlapping passages. Retrieval approaches evaluated across 24 clinical questions included:
- **Lexical:** BM25 ($k_1=1.5, b=0.75$).
- **Dense:** Sentence-Transformers `all-MiniLM-L6-v2` (cosine similarity).
- **Hybrid:** Reciprocal Rank Fusion (RRF, $k=60$).

An open-weight instruction-tuned LLM (Qwen2.5-1.5B-Instruct) generated clinical summaries across four experimental configurations:
- **Config A:** Parametric baseline (no retrieval context).
- **Config B:** Retrieval augmented without citation instruction.
- **Config C:** Retrieval augmented with citation instruction.
- **Config D:** Evidence-constrained RAG (mandatory inline passage citations and explicit abstention instructions for unanswerable questions).

157 atomic propositions (88 in Config C, 69 in Config D) were extracted and independently scored by ML research engineers for strict groundedness, lenient groundedness, and unsupported claim rate. Because the LLM generated different numbers of atomic claims per configuration (88 for Config C, 69 for Config D), direct statistical comparison of claim-level proportions is methodologically limited; per-configuration metrics are reported descriptively. Abstention accuracy was evaluated on 6 out-of-corpus questions.

### 3.9 Statistical Analysis
Paired comparisons on the internal test set ($N=4,828$) were evaluated using two-sided paired bootstrap resampling ($B=2,500$ iterations) and continuity-corrected McNemar tests. Multiplicity was controlled using the Holm-Bonferroni step-down procedure. Seed-level differences were evaluated using Student's $t$-distribution ($df = 2$ for architecture comparisons, $df = 5$ for preprocessing).

---

## 4. Results

### 4.1 Dataset Audit and Confounding Analysis
Evaluation of the 32,018 reconstructed images confirmed severe baseline confounding. The Cramér's $V$ statistic was $0.6914$ ($p < 0.0001$). Metadata-only logistic regression predicted the data source with $97.74\%$ accuracy. A ResNet-18 model trained on raw downsampled images predicted the source hospital with $94.84\%$ accuracy, demonstrating that chest radiographs retain pervasive scanner-specific visual signatures.

### 4.2 Architecture Benchmarking (Internal Test Set, N = 4,828)
Table 1 summarizes the performance of all four architectures across three random initialization seeds on Arm 2 preprocessing.

**Table 1: Four-Architecture Multi-Seed Performance Summary on Internal Test Cohort ($N=4,828$).**
| Architecture | Parameters | Latency (B=1) | Macro-F1 (Mean ± SD) | Accuracy (Mean ± SD) | Balanced Acc (Mean ± SD) | ROC-AUC (Mean ± SD) | Pneumonia F1 | COVID-19 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Swin-Tiny** | 27.52M | 12.4 ms | **80.42% ± 0.80%** | **80.53% ± 1.01%** | **82.92% ± 1.50%** | **0.9318 ± 0.003** | 62.07% | 94.09% |
| **DenseNet121** | 6.96M | 19.8 ms | 79.72% ± 0.52% | 80.24% ± 0.54% | 81.60% ± 1.17% | 0.9194 ± 0.002 | 59.44% | **94.66%** |
| **EfficientNet-B0**| 4.01M | 3.8 ms | 77.43% ± 0.56% | 77.98% ± 0.73% | 79.36% ± 0.12% | 0.9005 ± 0.005 | 56.49% | 92.51% |
| **ResNet50** | 23.51M | 6.4 ms | 76.60% ± 1.44% | 76.52% ± 1.01% | 78.30% ± 2.25% | 0.9097 ± 0.005 | 57.23% | 90.64% |

Both Swin-Tiny and DenseNet121 significantly outperformed ResNet50 and EfficientNet-B0 ($p \le 0.0024$ after Holm-Bonferroni correction). However, comparing Swin-Tiny to DenseNet121 yielded:
- **Architecture-Level Mean Difference:** $+0.70\%$ macro-F1 (sample $s = 1.27\%$, $\text{SE} = 0.73\%$, Student's $t$ $95\%\text{ CI: } [-2.46\%, +3.86\%]$, $p = 0.4402$). The difference is **not statistically significant**.
- **Matched-Seed Observations:** On Seed 42, DenseNet121 achieved higher accuracy ($80.86\%$ vs $80.39\%$). On Seed 123, Swin-Tiny achieved higher macro-F1 ($81.01\%$ vs $79.16\%$). On Seed 456, **DenseNet121 achieved both higher macro-F1 ($80.17\%$ vs $79.51\%$) and higher accuracy ($79.93\%$ vs $79.60\%$)**.
- **Selected Frozen-Checkpoint Comparison:** Comparing Swin-Tiny Seed 123 to DenseNet121 Seed 456 yielded a macro-F1 difference of $+0.84\%$ ($81.01\%$ vs $80.17\%$, paired bootstrap $95\%\text{ CI: } [-0.04\%, +1.74\%]$, unadjusted $p = 0.0640$, **Holm-adjusted $p = 0.1168$ — Not Significant**).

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

### 4.5 Visual Radiograph Retrieval
On the 600-query / 6,000-gallery retrieval benchmark, DenseNet121 embeddings significantly outperformed Swin-Tiny embeddings (Table 4).

**Table 4: Visual Radiograph Retrieval Benchmark Performance.**
| Retrieval Approach | Embedding Dim | Precision@1 | Precision@5 | Precision@10 | MRR | Truncated mAP | nDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DenseNet121 (Frozen)** | 1024 | **69.17%** | **61.50%** | 58.22% | **0.7938** | **0.7737** | **0.6027** |
| **Swin-Tiny (Frozen)** | 768 | 61.67% | 60.30% | **59.20%** | 0.7376 | 0.7045 | 0.6017 |
| **Spatial Baseline** | 256 | 33.50% | 33.60% | 33.45% | 0.3525 | 0.3508 | 0.3352 |

DenseNet121 achieved an absolute advantage of **$+7.50\%$ in Precision@1** ($95\%\text{ CI: } [+3.83\%, +11.17\%]$, paired bootstrap $p = 0.0008$, McNemar $b=92, c=47, p=0.0002$). Local convolutional representations better capture diagnostic category similarity than windowed transformer self-attention.

### 4.6 Medical Document Retrieval
Under deduplicated document ranking across 24 clinical questions, BM25 achieved an mAP of **$0.9361$** compared to **$0.8524$** for MiniLM (difference $+0.0837$, unadjusted paired bootstrap $p = 0.0408$, Holm-adjusted $p = 0.1224$, **not statistically significant** after multiplicity correction). Hybrid RRF achieved $0.8861$ mAP. No pairwise medical retrieval comparison survived Holm-Bonferroni correction across the three-method family. BM25 performed exceptionally well because guideline queries used exact medical terms (e.g., "ground-glass opacity", "reverse transcription polymerase chain reaction") matching document headings directly.

### 4.7 Evidence-Constrained RAG and Downstream Error Cascading
Evaluation across 157 atomic propositions demonstrated that under evidence-constrained prompting (Config D), the unsupported claim rate was **$13.04\%$** ($9/69$ atomic claims) compared to **$19.32\%$** ($17/88$ atomic claims) under Config C. Because the two configurations produced different numbers of atomic claims per answer (69 vs 88 total), these proportions are computed over different denominators and cannot be compared by a standard paired statistical test. The directional pattern suggests that strict evidence-grounding constraints may reduce unsupported generation, but formal statistical confirmation would require question-level paired analysis. Strict groundedness reached **$85.51\%$** in Config D, and the model achieved **$66.67\%$** ($4/6$) abstention accuracy on out-of-corpus queries with a low false-abstention rate ($4.17\%$, $1/24$).

However, end-to-end qualitative tracing revealed an architectural vulnerability: **cascading error propagation**. In Case 4 (a Kermany 2-year-old child with bacterial pneumonia), Swin-Tiny misclassified the radiograph as COVID-19 with $92.4\%$ confidence due to severe pediatric distribution shift. The downstream RAG pipeline retrieved COVID-19 literature passages and generated: *"Impression: Multifocal peripheral ground-glass opacities consistent with acute COVID-19 [covid19_ct_findings]"*. A clinician reviewing the text report would be misled into initiating inappropriate clinical isolation.

### 4.8 Preprocessing Pipeline Comparison
Comparing compound Arm 4 (percentile clipping + CLAHE) to Arm 2 (standard letterbox) across six matched seed pairs yielded a mean test macro-F1 difference of **$-0.59\% \pm 0.65\%$** (Student's $t$ $95\%\text{ CI: } [-1.28\%, +0.09\%]$, $t = -2.2452, p = 0.0747$). On validation, two of six seeds showed positive differences ($+0.16\%$ and $+3.48\%$). Because Arm 4 compounded clipping with CLAHE and the confidence interval crossed zero, the standalone claim that CLAHE is ineffective was formally retracted. Arm 2 was retained for computational parsimony ($1.5\times$ to $2.6\times$ faster CPU training).

### 4.9 Inference Latency Profile
Hardware timing with CUDA synchronization on an NVIDIA RTX 4060 GPU reconciled previous reporting discrepancies:
- **Single-Image ($B=1$, Synchronized):** Swin-Tiny executed in **$12.40\text{ ms}$ median** ($13.59\text{ ms}$ mean); DenseNet121 executed in **$19.84\text{ ms}$ median** ($22.41\text{ ms}$ mean). DenseNet121 was slower at $B=1$ due to host-to-device kernel launch overhead across its 121 concatenated convolutional layers.
- **Batched Throughput ($B=32$, Amortized):** DenseNet121 was faster, executing in **$2.11\text{ ms}$ / sample** compared to **$3.06\text{ ms}$ / sample** for Swin-Tiny.
- **Full Visual Retrieval Pipeline:** Single-query point-of-care query latency averaged **$60.68\text{ ms}$ mean** ($68.89\text{ ms}$ median, $80.31\text{ ms}$ p95), dominated by CPU DICOM decompression ($35.84\text{ ms}$) and GPU feature extraction ($26.96\text{ ms}$).

---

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

---

## Declarations

**Ethics Approval:** [AUTHOR INPUT REQUIRED: Institutional Review Board Approval Number or Exemption Notice]  
**Informed Consent:** [AUTHOR INPUT REQUIRED: Patient De-identification Confirmation]  
**Funding:** [AUTHOR INPUT REQUIRED: Grant Numbers and Funding Agencies or "None"]  
**Conflict of Interest:** [AUTHOR INPUT REQUIRED: Financial Disclosures or "The authors declare no competing interests"]  
**Data Availability:** Code and evaluation manifests are available at [AUTHOR INPUT REQUIRED: GitHub / Zenodo URL].  
**Author Contributions:** [AUTHOR INPUT REQUIRED: CRediT Author Contributions Statement]  

---

## References

[1] Raoof, S., Feigin, D., Sung, A., Raoof, S., Irugulpati, L., & Rosenow, E. C., 3rd. (2012). Interpretation of plain chest roentgenogram. *Chest*, 141(2), 545-558.  
[2] Irvin, J., Rajpurkar, P., Ko, M., Yu, Y., Ciurea-Ilcus, S., Chute, C., et al. (2019). CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison. *AAAI Conference on Human Computation and Crowdsourcing*, 33(1), 590-597.  
[3] Zech, J. R., Badgeley, M. A., Liu, M., Costa, A. B., Titano, J. J., & Oermann, E. K. (2018). Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study. *PLOS Medicine*, 15(11), e1002683.  
[4] DeGrave, A. J., Janizek, J. D., & Lee, S. I. (2021). AI for radiographic COVID-19 detection frequently relies on superficial shortcuts. *Nature Machine Intelligence*, 3(7), 610-619.  
[5] Rajpurkar, P., Chen, E., Banerjee, O., & Topol, E. J. (2022). AI in health and medicine. *Nature Medicine*, 28(1), 31-38.  
[6] Shamshad, F., Khan, S., Zamir, S. W., Khan, M. H., Hayat, M., Khan, F. S., & Fu, H. (2023). Transformers in medical imaging: A survey. *Medical Image Analysis*, 88, 102802.  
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
