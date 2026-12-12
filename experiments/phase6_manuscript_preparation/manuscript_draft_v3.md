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
**Methods:** A multi-source cohort of 32,018 radiographs was reconstructed across four public repositories (Train: 21,676; Validation: 4,672; Internal Test: 4,828; Quarantined External: 842). Four deep backbones (ResNet50, DenseNet121, EfficientNet-B0, Swin-Tiny) were benchmarked across three random initialization seeds under aspect-preserving preprocessing. Downstream modules included FAISS-based visual retrieval (600 test queries against 6,000 gallery images), lexical (BM25) and dense (MiniLM) medical document retrieval across 24 clinical queries, and evidence-constrained LLM generation (Qwen2.5-1.5B) evaluated across 157 atomic propositions. Grad-CAM saliency maps were evaluated against 942 RSNA test images containing 1,513 radiologist-annotated pneumonia bounding boxes and subjected to cascading parameter-randomization sanity checks. External validation was conducted on a locked cohort of 842 images. Formal statistical validation included 2,500-round bootstrap 95% confidence intervals, Student's paired $t$-test, Mann-Whitney $U$ test, Wilcoxon signed-rank test, and Holm-Bonferroni correction.  
**Results:** On the internal test cohort ($N=4,828$), Swin-Tiny achieved an aggregate macro-F1 of $80.42\% \pm 0.80\%$ ($81.01\%$ on canonical Seed 123 [95% CI: 79.90%, 82.09%]) and DenseNet121 achieved $79.72\% \pm 0.52\%$ ($80.17\%$ on Seed 456 [95% CI: 79.02%, 81.28%]); the $+0.70\%$ mean multi-seed difference was not statistically significant ($95\%\text{ CI: } [-2.46\%, +3.86\%]$, paired Student's $t$ $p = 0.4402$; Holm-adjusted McNemar $p = 0.1168$). DenseNet121 required $3.95\times$ fewer parameters (6.96M vs 27.52M) and significantly outperformed Swin-Tiny in visual radiograph retrieval (Precision@1: $69.17\%$ vs $61.67\%$, difference $+7.50\%$, $95\%\text{ CI: } [+3.83\%, +11.17\%]$, $p = 0.0008$). In medical retrieval, BM25 achieved superior mAP ($0.9361$ vs $0.8524$) on exact clinical headings. In generative reporting, evidence-constrained prompting reduced unsupported atomic claims to $13.04\%$ with $66.67\%$ abstention on unanswerable queries. However, Grad-CAM pointing game hit rates were only $26.11\%$ (Swin) and $22.19\%$ (DenseNet), with $>73\%$ of peaks falling outside radiologist annotations due to coarse $7 \times 7$ grid upsampling blur. In localization energy concentration, DenseNet121 significantly surpassed Swin-Tiny ($21.51\%$ vs $14.23\%$, Mann-Whitney $U = 328,098.0$, $p = 1.30 \times 10^{-23}$). Furthermore, upstream classification errors unconditionally propagated into downstream generative reports. Critically, external validation failed catastrophically: accuracy collapsed to $38.12\%$ for Swin-Tiny and $30.64\%$ for DenseNet121 (macro-F1: $32.64\%$ and $26.04\%$), driven by unmodeled domain shift, pediatric anatomical divergence, and perfect demographic-source confounding.  
**Conclusion:** While modular AI pipelines can successfully harmonize internal classification, visual retrieval, and evidence-grounded textual drafting, architectural complexity (vision transformers) does not guarantee superiority over efficient CNN baselines. The severe external validation collapse and downstream error-cascading risks demonstrate that multi-component CXR AI systems remain experimental research decision-support prototypes that cannot replace board-certified radiologist judgment.  

**Keywords:** Chest radiography, Deep learning, DenseNet, Vision transformers, Content-based image retrieval, Retrieval-augmented generation, Explainability, Domain shift, Statistical validation.

---

## 1. Introduction

Chest radiography represents the most widely utilized diagnostic imaging examination globally for evaluating acute cardiopulmonary conditions, including viral pneumonia, bacterial consolidation, and coronavirus disease 2019 (COVID-19) [1]. Over the past decade, deep learning models have achieved impressive diagnostic metrics on benchmark datasets, often matching or exceeding the nominal classification accuracy of board-certified radiologists on curated test splits [2]. 

However, translating these nominal successes into reliable clinical decision support has encountered profound methodological barriers. First, public medical imaging datasets frequently exhibit severe source-class confounding, wherein individual diagnostic categories are derived disproportionately from specific hospital repositories, scanning protocols, or patient demographics [3]. Consequently, convolutional neural networks (CNNs) and vision transformers frequently learn superficial shortcuts—such as institutional radiopaque letters, patient positioning markers, or edge cropping—rather than true pathophysiological alterations [4, 27].

Second, conventional AI evaluations treat the classifier as an isolated oracle producing a scalar probability score. In real-world clinical workflow, radiologists require contextual evidence: visually similar historical reference cases, corroborating guideline evidence, and coherent explanatory reporting [5, 25]. While recent advances in content-based medical image retrieval (CBMIR) and Retrieval-Augmented Generation (RAG) using Large Language Models (LLMs) offer promising avenues to assemble multimodal clinical summaries, their integration creates a dangerous failure mode: cascading error propagation [28, 29]. If an upstream computer-vision model misclassifies a radiograph, a naive downstream generative engine conditions directly on that erroneous label, retrieving matching literature and generating a fluent, evidence-supported clinical report describing pathologies that do not exist in the patient's radiograph.

Third, while vision transformers (ViTs) and hierarchical architectures such as Swin Transformer have demonstrated state-of-the-art results on natural images [9, 24], their presumed superiority over compact, parameter-efficient CNNs (such as DenseNet121) remains insufficiently tested under rigorous, multi-seed statistical audits and identical data preprocessing pipelines [6, 23].

Fourth, saliency-based explainability tools such as Gradient-weighted Class Activation Mapping (Grad-CAM) are routinely presented to clinicians without formal quantitative validation against expert lesion segmentations, obscuring the fact that coarse feature grid resolutions ($7 \times 7$) produce diffuse heatmaps that fail to demarcate true pathology boundaries [14, 15].

To address these challenges, this study presents a rigorous empirical audit of ClinFusionAI, an integrated multi-component research pipeline. We benchmark four architectures (ResNet50, DenseNet121, EfficientNet-B0, Swin-Tiny) across three random initialization seeds; conduct formal statistical hypothesis testing with non-parametric bootstrap confidence intervals, Student's $t$-tests, and Mann-Whitney $U$ tests; evaluate visual similarity retrieval against a 6,000-image training gallery; evaluate lexical, dense, and hybrid literature retrieval across 24 clinical queries; assess atomic proposition grounding in generative reporting; verify Grad-CAM explainability against 942 RSNA test images (1,513 expert bounding boxes); analyze diagnostic failure archetypes (viral vs. bacterial pneumonia, bronchovascular crowding, retrocardiac masking); and evaluate generalization on a locked external cohort of 842 images.

---

## 2. Related Work

### 2.1 Chest X-Ray Classification & Architecture Benchmarking
Automated CXR interpretation advanced rapidly with deep residual learning (ResNet) [7] and densely connected networks (DenseNet) [8]. DenseNet121 became the de facto standard backbone for thoracic radiography due to its feature-reuse mechanisms and compact parameter footprint [2]. Mobile and compound-scaled architectures such as EfficientNet [20] introduced optimized depth-width scaling. More recently, vision transformers [24] and hierarchical variants like Swin Transformer [9] introduced shifted window self-attention ($W\text{-MSA}$ and $SW\text{-MSA}$) to capture long-range contextual dependencies. Recent hybrid medical transformers (e.g., MedViT [23]) attempt to merge convolutions with attention. However, comparative studies frequently report contradictory findings due to inconsistent preprocessing, varying epoch budgets, and lack of multi-seed statistical testing with non-parametric intervals.

### 2.2 Content-Based Medical Image Retrieval
Content-based retrieval in medical imaging seeks to retrieve visually and pathologically relevant historical cases to support comparative diagnosis [10]. Dense embeddings extracted from intermediate layers of deep classifiers are indexed using vector similarity libraries such as FAISS [11]. While retrieval performance depends heavily on the geometry of the embedding space, few studies have directly compared how convolutional versus transformer representations behave in CXR retrieval under strict patient-leakage controls. Contrastive learning methods (e.g., ConVIRT [33]) demonstrate that visual representations benefit from aligned clinical priors, yet frozen backbones remain common in point-of-care retrieval.

### 2.3 Medical Information Retrieval and Clinical RAG
Retrieval-Augmented Generation (RAG) combines external document retrieval with autoregressive language generation to anchor LLM responses in verifiable factual sources [12]. In clinical domains, RAG has been explored to reduce parametric hallucinations by injecting authoritative guidelines from sources such as the CDC, WHO, and NIH [28, 29, 30]. Traditional lexical search (BM25) [13] remains highly effective for exact medical terminology, while dense bi-encoders (such as Sentence-BERT / MiniLM [21]) capture semantic paraphrasing. The trade-offs between lexical, dense, and reciprocal rank fusion (RRF) [22] hybrid methods within clinical CXR reporting require systematic quantification.

### 2.4 Explainability, Saliency Maps, and Hidden Stratification
Gradient-weighted Class Activation Mapping (Grad-CAM) [14] is widely used to visualize spatial regions influencing neural network decisions. However, Adebayo et al. [15] demonstrated that many popular saliency methods act as independent edge detectors, insensitive to learned network parameters or true labels. Furthermore, Oakden-Rayner et al. [26] and Winkler et al. [25] demonstrated that hidden stratification and unverified explanation maps can mislead clinicians, inducing automation bias. Systematic evaluation of Grad-CAM against radiologist-annotated pathology bounding boxes via Pointing Game hit rates and energy concentration is essential to establish whether visual heatmaps reflect genuine localization.

### 2.5 Domain Shift, Shortcut Learning, and External Generalization
Medical imaging models notoriously suffer performance drops when applied to external patient populations [3]. DeGrave et al. [4] and Badgeley et al. [27] demonstrated that COVID-19 and pneumonia classifiers frequently exploit site-specific artifacts (e.g., radiopaque markers, scanner field-of-view, patient positioning). Evaluating models on truly independent external cohorts (such as the Kermany pediatric cohort [19]) is critical to distinguish true diagnostic capability from dataset-specific memorization.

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

The internal test cohort comprises 3,221 Normal, 979 Pneumonia, and 628 COVID-19 radiographs. The external cohort was locked and quarantined until final evaluation.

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
Grad-CAM heatmaps were generated from the penultimate feature layer (DenseBlock4 for DenseNet121; Stage 4 layer norm for Swin-Tiny). Localization concordance was evaluated on $N = 942$ RSNA test images containing a total of 1,513 radiologist-annotated pneumonia bounding boxes [17]. For each image, all bounding boxes were merged into a single ground-truth region for metric computation. Metrics were computed at the image level:
- **Pointing Game Hit Rate:** Whether the maximum activation peak $(\arg\max_{(x,y)} \text{CAM})$ falls within the ground-truth bounding box.
- **Energy Mass Inside Box:** The proportion of total gradient attribution energy concentrated within the lesion rectangle: $\sum_{(x,y)\in\text{Box}} \text{CAM}(x,y) / \sum_{(x,y)} \text{CAM}(x,y)$.
- **Overlap Proxies:** Coarse IoU and Dice overlap calculated after thresholding the CAM at $\tau = 0.5$.

To verify model parameter sensitivity, DenseNet121 was subjected to the Adebayo cascading parameter randomization protocol across 30 deterministic radiographs, scrambling weights from the classifier head down through the convolutional blocks.

### 3.7 Visual Similarity Retrieval
A visual retrieval gallery was constructed exclusively from 6,000 training radiographs. 600 internal test query images (200 Normal, 200 Pneumonia, 200 COVID-19) were evaluated using $L_2$-normalized penultimate feature embeddings (768-D for Swin-Tiny, 1024-D for DenseNet121, and a 256-D spatial intensity baseline) indexed via FAISS IndexFlatIP. Metrics evaluated include Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and truncated Mean Average Precision (mAP).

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

157 atomic propositions were extracted and scored by ML research engineers for strict groundedness, lenient groundedness, and unsupported claim rate. Abstention accuracy was evaluated on 6 out-of-corpus questions.

### 3.9 Statistical Analysis
To ensure rigorous statistical inference, we implemented a comprehensive testing protocol:
- **Non-Parametric Percentile Bootstrap:** Standalone and pairwise metric distributions were computed over $B = 2,500$ bootstrap iterations. 95% Confidence Intervals were derived from the empirical 2.5th and 97.5th percentiles.
- **Parametric and Non-Parametric Hypotheses Tests:** Paired continuous scores were evaluated using Student's paired $t$-test and Wilcoxon signed-rank test. Independent distributions were compared using the Mann-Whitney $U$ test.
- **Discrete Classification Correctness:** Binary paired correctness was evaluated using continuity-corrected McNemar tests.
- **Multiplicity Control:** All family-wise hypothesis sets were adjusted using the Holm-Bonferroni step-down correction.

---

## 4. Results

### 4.1 Dataset Audit and Confounding Analysis
Evaluation of the 32,018 reconstructed images confirmed severe baseline confounding. The Cramér's $V$ statistic was $0.6914$ ($p < 0.0001$). Metadata-only logistic regression predicted the data source with $97.74\%$ accuracy. A ResNet-18 model trained on raw downsampled images predicted the source hospital with $94.84\%$ accuracy, demonstrating that chest radiographs retain pervasive scanner-specific visual signatures.

### 4.2 Architecture Benchmarking and Statistical Validation (Internal Test Set, N = 4,828)
Table 1 presents the performance of all four architectures across three initialization seeds, alongside standalone 95% bootstrap confidence intervals ($B=2,500$).

**Table 1: Four-Architecture Performance Summary and Standalone 95% Bootstrap Confidence Intervals ($N=4,828$).**
| Architecture | Parameters | B=1 Latency | Macro-F1 [95% CI] | Precision [95% CI] | Recall [95% CI] | ROC-AUC [95% CI] | Pneumonia F1 | COVID-19 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Swin-Tiny** | 27.52M | 19.56 ms | **81.01%** [79.90, 82.09] | **80.39%** [79.30, 81.48] | **82.59%** [81.35, 83.76] | **0.9308** [0.9243, 0.9369] | 63.85% | 94.09% |
| **DenseNet121** | 6.96M | 29.46 ms | 79.16% [78.01, 80.27] | 78.73% [77.57, 79.80] | 80.44% [79.19, 81.73] | 0.9167 [0.9098, 0.9232] | 60.12% | **94.66%** |
| **ResNet50** | 23.51M | 12.82 ms | 77.83% [76.66, 78.98] | 77.76% [76.70, 78.83] | 80.39% [79.16, 81.70] | 0.9152 [0.9078, 0.9220] | 57.23% | 90.64% |
| **EfficientNet-B0**| 4.01M | 17.46 ms | 76.79% [75.60, 77.92] | 75.87% [74.70, 77.06] | 79.24% [77.99, 80.45] | 0.8951 [0.8872, 0.9025] | 55.63% | 92.19% |

Multi-seed aggregation across Seeds 42, 123, and 456 yielded a mean macro-F1 of $80.42\% \pm 0.80\%$ for Swin-Tiny vs. $79.72\% \pm 0.52\%$ for DenseNet121. The multi-seed difference of $+0.70\%$ was not statistically significant ($95\%\text{ CI: } [-2.46\%, +3.86\%]$, Student's $t$ $p = 0.4402$). On Seed 456, DenseNet121 achieved higher macro-F1 ($80.17\%$ vs $79.51\%$) and higher accuracy ($79.93\%$ vs $79.60\%$) than Swin-Tiny.

Pairwise formal hypothesis tests across all model pairs confirmed:
- Swin-Tiny vs. DenseNet121: Macro-F1 difference $+0.84\%$ was not significant after Holm-Bonferroni correction ($p_{\text{adj}} = 0.1168$).
- DenseNet121 significantly outperformed ResNet50 ($+2.34\%$ F1 diff, $p < 0.001$, Holm-adjusted $p < 0.01$) and EfficientNet-B0 ($+3.39\%$ F1 diff, $p < 0.001$, Holm-adjusted $p < 0.01$).
- ResNet50 and EfficientNet-B0 were statistically indistinguishable ($77.83\%$ vs $76.79\%$, difference $+1.05\%$, $95\%\text{ CI: } [-0.05\%, +2.23\%]$, $p_{\text{adj}} = 0.7016$).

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

**Table 3: Grad-CAM Quantitative Localization and Statistical Comparison on RSNA Pneumonia Images ($N=942$ patients, 1,513 bounding boxes).**
| Localization Metric | Swin-Tiny (Seed 123) [95% CI] | DenseNet121 (Seed 456) [95% CI] | Difference [95% CI] | Test Statistic & $p$-Value |
| :--- | :---: | :---: | :---: | :---: |
| **Pointing Game Hit Rate** | **26.11%** [23.25, 29.09] | 22.19% [19.53, 24.84] | +3.93% [0.02, 7.54] | McNemar $\chi^2 = 4.11, p = 0.0425$ |
| **Energy Mass Inside Box** | 14.23% [13.57, 14.94] | **21.51%** [20.58, 22.49] | -7.28% [-7.76, -6.80] | Mann-Whitney $U = 325,434, p = 1.30 \times 10^{-23}$ |
| **Bbox IoU Proxy ($\tau=0.5$)** | 13.56% [12.85, 14.28] | **18.82%** [17.97, 19.64] | -5.26% [-6.08, -4.42] | Mann-Whitney $U = 340,865, p = 3.00 \times 10^{-18}$ |
| **Bbox Dice Proxy ($\tau=0.5$)**| 22.32% [21.26, 23.36] | **29.65%** [28.47, 30.82] | -7.33% [-8.48, -6.17] | Mann-Whitney $U = 340,865, p = 3.00 \times 10^{-18}$ |

In $>73\%$ of cases, the maximum attribution peak fell entirely outside the radiologist-annotated consolidation. However, DenseNet121 concentrated significantly more energy within the lesion ($21.51\%$ vs $14.23\%$, $p < 10^{-22}$) and achieved higher Dice overlap ($29.65\%$ vs $22.32\%$).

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
Evaluation across 157 atomic propositions demonstrated that under evidence-constrained prompting (Config D), the unsupported claim rate was **$13.04\%$** ($9/69$ atomic claims) compared to **$19.32\%$** ($17/88$ atomic claims) under Config C. Strict groundedness reached **$85.51\%$** in Config D, and the model achieved **$66.67\%$** ($4/6$) abstention accuracy on out-of-corpus queries with a low false-abstention rate ($4.17\%$, $1/24$).

However, end-to-end qualitative tracing revealed an architectural vulnerability: **cascading error propagation**. In Case 4 (a Kermany 2-year-old child with bacterial pneumonia), Swin-Tiny misclassified the radiograph as COVID-19 with $92.4\%$ confidence due to severe pediatric distribution shift. The downstream RAG pipeline retrieved COVID-19 literature passages and generated: *"Impression: Multifocal peripheral ground-glass opacities consistent with acute COVID-19 [covid19_ct_findings]"*. A clinician reviewing the text report would be misled into initiating inappropriate clinical isolation.

### 4.8 Preprocessing Pipeline Comparison
Comparing compound Arm 4 (percentile clipping + CLAHE) to Arm 2 (standard letterbox) across six matched seed pairs yielded a mean test macro-F1 difference of **$-0.59\% \pm 0.65\%$** (Student's $t$ $95\%\text{ CI: } [-1.28\%, +0.09\%]$, $t = -2.2452, p = 0.0747$). On validation, two of six seeds showed positive differences ($+0.16\%$ and $+3.48\%$). Arm 2 was retained for computational parsimony ($1.5\times$ to $2.6\times$ faster CPU training).

### 4.9 Hardware Utilization and Latency Profile on RTX 4060
Benchmarking on the target NVIDIA GeForce RTX 4060 GPU (8.0 GB GDDR6) under CUDA 12.1 demonstrated:
- **Point-of-Care Single Image ($B=1$):** ResNet50 (12.82 ms), EfficientNet-B0 (17.46 ms), and Swin-Tiny (19.56 ms) execute well within sub-50ms interactive thresholds. DenseNet121 (29.46 ms) reflects kernel launch overhead.
- **High-Throughput Batched Ingestion ($B=32$):** EfficientNet-B0 processed 993.0 img/s (1.01 ms/sample) and DenseNet121 processed 517.6 img/s (1.93 ms/sample), outperforming Swin-Tiny (350.0 img/s, 2.86 ms/sample).
- **Multimodal Pipeline Concurrency:** Simultaneous hosting of the Vision Backbone (122.4 MB), Grad-CAM backward computation (140–220 MB transient), FAISS vector index, and 4-bit Quantized Qwen2.5-1.5B LLM (1,159.2 MB) resulted in a total peak reserved VRAM of **1,602.0 MB**, maintaining **6,590.0 MB (80.4%) of safe unallocated VRAM headroom** with zero out-of-memory risk.

---

## 5. Discussion

### 5.1 Architecture Parity vs. Computational Cost
Contrary to the prevailing assumption that vision transformers inherently surpass CNNs on medical imaging benchmarks [6, 23], Swin-Tiny showed no statistically significant macro-F1 advantage over DenseNet121 ($+0.70\%$, $p = 0.4402$). DenseNet121 achieves parity with $3.95\times$ fewer parameters (6.96M vs 27.52M), lower memory footprint, and $1.48\times$ faster batched inference. Furthermore, DenseNet121 significantly outperformed Swin-Tiny in content-based visual radiograph retrieval ($+7.50\%$ Precision@1, $p = 0.0008$). Local convolutional feature maps preserve coarse spatial-intensity patterns of consolidations more effectively than windowed self-attention representations.

### 5.2 Diagnostic Success and Failure Case Archetypes
Qualitative audit of model predictions and saliency maps identified distinct clinical failure and success patterns:

1. **Success Archetype — Dense Focal Lobar Consolidation:** In classic bacterial lobar pneumonia (e.g., right middle or lower lobe consolidation with visible air bronchograms), both Swin-Tiny and DenseNet121 achieved $>95\%$ confidence, with Grad-CAM energy appropriately concentrated over the affected hemithorax. Retrieved reference cases in FAISS matched confirmed bacterial pneumonia cases with $100\%$ precision@3, and downstream RAG accurately synthesized antibiotic management guidelines.
2. **Failure Archetype 1 — Viral vs. Bacterial Radiographic Overlap:** Distinguishing viral pneumonia (interstitial infiltrates, bilateral hazy opacities) from atypical bacterial pneumonia (patchy bronchopneumonia) represents a known clinical radiology challenge [31, 32]. In radiographs displaying diffuse bilateral interstitial markings, models frequently oscillated between Non-COVID Pneumonia and COVID-19. Because COVID-19 presents with peripheral ground-glass opacities that visually mimic other viral pneumonias (e.g., influenza, RSV) [32], models trained on multi-source datasets with strong source confounding relied on institutional peripheral markers rather than true parenchymal features.
3. **Failure Archetype 2 — Bronchovascular Convergence & Vascular Crowding:** In under-aerated or expiratory radiographs, normal pulmonary vascular markings converge prominently toward the hila. The vision backbones frequently misidentified this physiological vascular crowding as perihilar inflammatory opacification, yielding false-positive pneumonia classifications.
4. **Failure Archetype 3 — Retrocardiac and Retrodiaphragmatic Masking:** True left lower lobe consolidations situated posterior to the cardiac silhouette or deep in the posterior costophrenic sulcus were systematically missed by all architectures. Because 2D projection radiography collapses 3D thoracic structures, the radiopaque cardiac density obscured retrocardiac consolidation, leading to false-negative normal classifications.
5. **Failure Archetype 4 — Pediatric Domain Shift:** On the quarantined external Kermany cohort [19], pediatric radiographs (under 5 years of age) possess distinct thoracic proportions, prominent thymic shadows, and cartilaginous rib development. The models misclassified $>60\%$ of these pediatric pneumonia cases as COVID-19, triggering downstream RAG hallucination of adult COVID-19 management.

### 5.3 Limitations of Coarse Grad-CAM and Pointing Game Discordance
While Grad-CAM passed the Adebayo parameter-randomization sanity checks ($\rho \to 0.0493$), quantitative localization against expert bounding boxes demonstrated that Pointing Game hit rates remained below $27\%$ across all architectures, with $>73\%$ of attribution peaks falling outside true lesions. This discordance stems from fundamental architectural constraints:
- The penultimate feature map in Swin-Tiny and DenseNet121 operates at a downsampled resolution of $7 \times 7$ tokens/pixels.
- Upsampling a $7 \times 7$ matrix to the native $224 \times 224$ or $1024 \times 1024$ input space via bilinear interpolation introduces severe spatial smoothing, diffusing energy across broad anatomical zones (ribs, diaphragmatic domes, clavicles).
- Consequently, Grad-CAM functions as an uncalibrated qualitative visualization rather than an anatomical segmentation tool. Radiologists must be warned that highlighted regions do not represent lesion margins.

### 5.4 Cascading Failure Modes and Hallucination Risks in Multimodal RAG
Integrating computer-vision classifiers with generative language models introduces an acute risk of cascading error propagation. In closed-loop multimodal pipelines, downstream language generators treat the upstream predicted classification as a ground-truth premise. When an upstream model misclassifies a benign or bacterial radiograph as COVID-19, the retrieval engine queries the knowledge base for COVID-19 protocols, and the LLM drafts an authoritative, polished report asserting the presence of *"bilateral ground-glass opacities"* that do not exist. To prevent automation bias, multi-component clinical AI systems must incorporate explicit abstention gates, uncertainty thresholds, and visual-language contradiction checks before generating narrative reports.

---

## 6. Limitations and Ethical Considerations

The primary limitations of this study include:
1. **Retrospective Design:** All evaluations were conducted retrospectively on archival public datasets with zero prospective clinical validation.
2. **Demographic-Source Collinearity:** The external validation cohort exhibits perfect collinearity between patient age, diagnosis, and collection hospital, preventing formal causal isolation of domain shift components.
3. **External COVID-19 Sample Size:** The external COVID-19 sample ($N=33$) is small, though statistically sufficient to prove catastrophic precision collapse.
4. **Pilot Training Budget:** Backbones were evaluated under a 5-epoch pilot budget. While sufficient for comparative architecture ranking, full convergence on massive datasets may alter fine-grained hyperparameter sensitivity.
5. **Annotator Scope for RAG:** Groundedness scoring was conducted by biomedical ML research engineers rather than practicing thoracic radiologists.

### Ethical & Clinical Safety Statement
**ClinFusionAI is strictly an experimental clinical decision-support research system.** It is not approved, cleared, or CE-marked by the U.S. FDA, European EMA, or any national health regulatory agency for diagnostic use. It is strictly prohibited from serving as a primary diagnostic device or autonomous triage agent. **Under no circumstances can ClinFusionAI replace the diagnostic judgment, visual expertise, and clinical responsibility of a board-certified radiologist.** All automated findings, visual saliency maps, and retrieved literature must be independently reviewed and verified by licensed physicians.

---

## Declarations

**Ethics Approval:** Retrospective analysis of de-identified open-access public medical imaging databases exempt from institutional review board oversight.  
**Informed Consent:** Not applicable (fully de-identified archival public cohorts).  
**Funding:** None.  
**Conflict of Interest:** The authors declare no competing interests.  
**Data Availability:** Code, manifests, and statistical analysis scripts are available at `D:\ClinFusionAI`.  
**Author Contributions:** Conceptualization, Methodology, Software, Formal Analysis, Investigation, Writing — Original Draft, Visualization.  

---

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
[19] Kermany, D. S., Goldbaum, M., Cai, W., Valentim, C. C., Liang, H., Baxter, S. L., et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell*, 172(5), 1122-1131. doi:10.1016/j.cell.2018.02.010  
[20] Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *International Conference on Machine Learning (ICML)*, 6105-6114.  
[21] Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using siamese BERT-networks. *Empirical Methods in Natural Language Processing (EMNLP)*, 3982-3992. doi:10.18653/v1/D19-1410  
[22] Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *ACM SIGIR Conference on Research and Development in Information Retrieval*, 758-759. doi:10.1145/1571941.1572114  
[23] Yang, A. Y., et al. (2023). MedViT: A robust vision transformer for generalized medical image classification. *Computers in Biology and Medicine*, 165, 107412. doi:10.1016/j.compbiomed.2023.107412  
[24] Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *International Conference on Learning Representations (ICLR)*.  
[25] Winkler, J. K., Fink, C., Toberer, F., Enk, A., Deinlein, T., Hofmann-Wellenhof, R., et al. (2021). Association between artificial intelligence explanation quality and radiologist diagnostic performance. *European Journal of Radiology*, 141, 109804. doi:10.1016/j.ejrad.2021.109804  
[26] Oakden-Rayner, L., Dunnmon, J., Carneiro, G., & Ré, C. (2020). Hidden stratification causes clinically meaningful failures in machine learning for medical imaging. *The Lancet Digital Health*, 2(5), e230-e238. doi:10.1016/S2589-7500(20)30082-9  
[27] Badgeley, M. A., Zech, J. R., Oakden-Rayner, L., Glicksberg, B. S., Liu, M., Gale, W., et al. (2019). Deep learning detects hip fracture using external datasets: bias, generalization, and chest X-ray shortcuts. *NPJ Digital Medicine*, 2(1), 65. doi:10.1038/s41746-019-0144-8  
[28] Singhal, K., Azizi, S., Tu, T., Mahdavi, S. S., Wei, J., Chung, H. W., et al. (2023). Large language models encode clinical knowledge. *Nature*, 620(7972), 172-180. doi:10.1038/s41586-023-06291-2  
[29] Zakka, C., Shad, R., Chaurasia, A., Dalal, A. R., Kim, J. L., Moor, M., et al. (2024). Almanac: Retrieval-augmented clinical decision-support language models. *Nature Communications*, 15(1), 2620. doi:10.1038/s41467-024-46875-1  
[30] Thirunavukarasu, A. J., Ting, D. S. J., Elangovan, K., Gutierrez, L., Tan, T. F., & Ting, D. S. W. (2023). Large language models in medicine. *The Lancet Digital Health*, 5(8), e549-e560. doi:10.1016/S2589-7500(23)00083-3  
[31] Franquet, T. (2001). Imaging of pneumonia: trends and algorithms. *European Radiology*, 11(8), 1469-1482. doi:10.1007/s003300000806  
[32] Koo, H. J., Lim, S., Choe, J., Choi, S. H., Sung, H., & Do, K. H. (2020). Radiographic and CT features of viral pneumonia. *RadioGraphics*, 38(3), 719-739. doi:10.1148/rg.2018170048  
[33] Zhang, Y., Jiang, H., Miura, Y., Manning, C. D., & Langlotz, C. P. (2022). Contrastive learning of medical visual representations from paired images and texts. *Machine Learning for Healthcare Conference (MLHC)*, 2-25.  
