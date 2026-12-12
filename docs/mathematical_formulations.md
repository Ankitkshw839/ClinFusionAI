# Mathematical Formulations and Technical Specifications
**ClinFusionAI Multi-Modal Research Platform**  
**Document ID:** `CF-DOC-MATH-01`  
**Version:** 1.0  
**Scope:** Core vision feature representations, metric space geometry, vector index similarity mechanics, and text retrieval formulations.

---

## 1. Swin-Tiny Hierarchical Feature Representation

### 1.1 Patch Partitioning and Linear Embedding
Given an input chest radiograph image $\mathbf{X} \in \mathbb{R}^{H \times W \times C}$ (where $H = W = 224$ and $C = 3$ channels):
1. The image is partitioned into non-overlapping patches of spatial size $P \times P$ ($P = 4$).
2. The number of resulting tokens is:
   $$\frac{H}{P} \times \frac{W}{P} = \frac{224}{4} \times \frac{224}{4} = 56 \times 56 = 3,136 \text{ tokens}$$
3. Each patch has raw flattened dimension $P \times P \times C = 4 \times 4 \times 3 = 48$. A linear projection layer projects each patch to an initial channel dimension $C_0 = 96$:
   $$\mathbf{z}_0 = \text{LinearEmbedding}(\text{Flatten}(\text{Patches}(\mathbf{X}))) \in \mathbb{R}^{3136 \times 96}$$

---

### 1.2 Shifted Window Multi-Head Self-Attention ($W\text{-MSA}$ and $SW\text{-MSA}$)
To maintain linear computational complexity with respect to image resolution, self-attention is computed within local, non-overlapping windows of $M \times M$ patches ($M = 7$).

#### Local Window Self-Attention:
For tokens $\mathbf{Z} \in \mathbb{R}^{M^2 \times d}$ within a window:
$$\mathbf{Q} = \mathbf{Z}\mathbf{W}_Q, \quad \mathbf{K} = \mathbf{Z}\mathbf{W}_K, \quad \mathbf{V} = \mathbf{Z}\mathbf{W}_V$$
$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}} + \mathbf{B}\right)\mathbf{V}$$
where:
- $d_k = d / h$ is the dimensionality of each attention head ($h$ heads).
- $\mathbf{B} \in \mathbb{R}^{M^2 \times M^2}$ represents the learnable relative position bias matrix, indexed by relative coordinate offsets $(\Delta x, \Delta y) \in [-M+1, M-1] \times [-M+1, M-1]$.

#### Window Shifting Mechanism:
Consecutive Swin Transformer blocks alternate between standard window partitioning and shifted window partitioning:
$$\hat{\mathbf{z}}^l = \text{W-MSA}(\text{LN}(\mathbf{z}^{l-1})) + \mathbf{z}^{l-1}$$
$$\mathbf{z}^l = \text{MLP}(\text{LN}(\hat{\mathbf{z}}^l)) + \hat{\mathbf{z}}^l$$
$$\hat{\mathbf{z}}^{l+1} = \text{SW-MSA}(\text{LN}(\mathbf{z}^l)) + \mathbf{z}^l$$
$$\mathbf{z}^{l+1} = \text{MLP}(\text{LN}(\hat{\mathbf{z}}^{l+1})) + \hat{\mathbf{z}}^{l+1}$$
where:
- $\text{LN}(\cdot)$ denotes Layer Normalization.
- $\text{W-MSA}$ uses regular window partitioning starting at $(0, 0)$.
- $\text{SW-MSA}$ shifts the window partition by $(\lfloor M/2 \rfloor, \lfloor M/2 \rfloor) = (3, 3)$ patches relative to the previous layer.
- Cross-boundary attention is efficiently handled via cyclic shifting combined with masked self-attention, preserving the total number of windows without padding.

---

### 1.3 Hierarchical Patch Merging
Across stages, spatial resolution is halved while channel capacity is doubled:
1. $2 \times 2$ neighboring patches are grouped:
   $$\mathbf{z} \in \mathbb{R}^{\frac{H'}{2} \times \frac{W'}{2} \times 4C'}$$
2. A linear projection maps $4C' \to 2C'$:
   $$\text{PatchMerging}(\mathbf{z}) = \text{Linear}_{4C' \to 2C'}(\mathbf{z})$$

#### Stage Dimensions in Swin-Tiny:
- **Stage 1:** $56 \times 56$ resolution, $C = 96$ channels, 2 blocks
- **Stage 2:** $28 \times 28$ resolution, $2C = 192$ channels, 2 blocks
- **Stage 3:** $14 \times 14$ resolution, $4C = 384$ channels, 6 blocks
- **Stage 4:** $7 \times 7$ resolution, $8C = 768$ channels, 2 blocks

#### Final Feature Extraction:
Before the final linear classification head, global spatial average pooling aggregates the $7 \times 7 = 49$ output tokens of Stage 4 into a single compact feature vector:
$$\mathbf{f}_{\text{swin}} = \frac{1}{49} \sum_{i=1}^{49} \mathbf{z}_{4, i} \in \mathbb{R}^{768}$$

---

## 2. $L_2$ Normalization

### 2.1 Vector Norm Definition
Let $\mathbf{v} \in \mathbb{R}^D$ represent an extracted raw feature vector ($D = 768$ for Swin-Tiny; $D = 1024$ for DenseNet121; $D = 2048$ for ResNet50; $D = 1280$ for EfficientNet-B0).

The Euclidean ($L_2$) norm is defined as:
$$\|\mathbf{v}\|_2 = \sqrt{\sum_{k=1}^D v_k^2} = \sqrt{\mathbf{v}^T \mathbf{v}}$$

### 2.2 Projection to Unit Hypersphere
To eliminate feature magnitude bias induced by varying image illumination, contrast, or activation scales, each feature vector is projected onto the unit hypersphere $\mathbb{S}^{D-1}$:
$$\tilde{\mathbf{v}} = \frac{\mathbf{v}}{\max\left(\|\mathbf{v}\|_2, \epsilon\right)}$$
where $\epsilon = 10^{-12}$ is a machine-precision floor that prevents division-by-zero on degenerate null vectors.

By construction:
$$\|\tilde{\mathbf{v}}\|_2 = \sqrt{\sum_{k=1}^D \left(\frac{v_k}{\|\mathbf{v}\|_2}\right)^2} = \sqrt{\frac{1}{\|\mathbf{v}\|_2^2} \sum_{k=1}^D v_k^2} = \sqrt{\frac{\|\mathbf{v}\|_2^2}{\|\mathbf{v}\|_2^2}} = 1.0$$

---

## 3. FAISS Inner Product Similarity and Cosine Equivalence Proof

### 3.1 Inner Product Similarity Metric
FAISS implements inner product similarity via the `IndexFlatIP` structure. For a query vector $\mathbf{x} \in \mathbb{R}^D$ and gallery vectors $\mathbf{y}_j \in \mathbb{R}^D$ ($j = 1, \dots, N$):
$$S_{\text{IP}}(\mathbf{x}, \mathbf{y}_j) = \langle \mathbf{x}, \mathbf{y}_j \rangle = \mathbf{x}^T \mathbf{y}_j = \sum_{k=1}^D x_k y_{j, k}$$

### 3.2 Definition of Cosine Similarity
The cosine similarity between arbitrary non-zero vectors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^D$ represents the cosine of their angle $\theta$:
$$S_{\text{cos}}(\mathbf{u}, \mathbf{v}) = \cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} = \frac{\sum_{k=1}^D u_k v_k}{\sqrt{\sum_{k=1}^D u_k^2} \sqrt{\sum_{k=1}^D v_k^2}}$$

### 3.3 Theorem: Exact Algebraic Equivalence
**Theorem:** *When vectors are $L_2$-normalized prior to ingestion, FAISS Inner Product similarity is identical to Cosine Similarity.*

**Proof:**
Let $\tilde{\mathbf{u}} = \frac{\mathbf{u}}{\|\mathbf{u}\|_2}$ and $\tilde{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$, such that $\|\tilde{\mathbf{u}}\|_2 = 1$ and $\|\tilde{\mathbf{v}}\|_2 = 1$.

Evaluating the inner product:
$$S_{\text{IP}}(\tilde{\mathbf{u}}, \tilde{\mathbf{v}}) = \sum_{k=1}^D \tilde{u}_k \tilde{v}_k$$
Substituting the normalized definitions:
$$S_{\text{IP}}(\tilde{\mathbf{u}}, \tilde{\mathbf{v}}) = \sum_{k=1}^D \left(\frac{u_k}{\|\mathbf{u}\|_2}\right) \left(\frac{v_k}{\|\mathbf{v}\|_2}\right)$$
Factoring out the scalar norms from the linear summation:
$$S_{\text{IP}}(\tilde{\mathbf{u}}, \tilde{\mathbf{v}}) = \frac{1}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} \sum_{k=1}^D u_k v_k = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} = S_{\text{cos}}(\mathbf{u}, \mathbf{v})$$
$\blacksquare$

### 3.4 Relationship to Squared Euclidean Distance
On the unit hypersphere $\mathbb{S}^{D-1}$, the squared Euclidean distance $d_E^2(\tilde{\mathbf{u}}, \tilde{\mathbf{v}})$ is strictly inversely proportional to the inner product:
$$d_E^2(\tilde{\mathbf{u}}, \tilde{\mathbf{v}}) = \|\tilde{\mathbf{u}} - \tilde{\mathbf{v}}\|_2^2 = \|\tilde{\mathbf{u}}\|_2^2 + \|\tilde{\mathbf{v}}\|_2^2 - 2 \langle \tilde{\mathbf{u}}, \tilde{\mathbf{v}} \rangle$$
Since $\|\tilde{\mathbf{u}}\|_2^2 = 1$ and $\|\tilde{\mathbf{v}}\|_2^2 = 1$:
$$d_E^2(\tilde{\mathbf{u}}, \tilde{\mathbf{v}}) = 2 - 2 S_{\text{IP}}(\tilde{\mathbf{u}}, \tilde{\mathbf{v}}) = 2(1 - S_{\text{cos}}(\mathbf{u}, \mathbf{v}))$$

#### Computational Consequence:
Maximizing inner product similarity directly minimizes Euclidean distance on the unit hypersphere. By pre-normalizing embeddings offline, FAISS evaluates nearest neighbors using highly optimized Level-3 BLAS General Matrix Multiplications (GEMM) without performing square root calculations during real-time retrieval queries.

---

## 4. Text Vectorization and Retrieval Formulations

ClinFusionAI employs a hybrid retrieval pipeline combining lexical keyword matching and dense bi-encoder semantic embeddings.

### 4.1 Lexical Vectorization: BM25Okapi Formulation
For a clinical text query $Q = \{q_1, q_2, \dots, q_m\}$ and a medical reference guideline document $D \in \mathcal{C}$ from corpus $\mathcal{C}$:
$$\text{Score}_{\text{BM25}}(D, Q) = \sum_{i=1}^m \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
where:
- $f(q_i, D)$ is the raw term frequency of query token $q_i$ in guideline document $D$.
- $|D|$ is the length of document $D$ in words.
- $\text{avgdl} = \frac{1}{|\mathcal{C}|} \sum_{D' \in \mathcal{C}} |D'|$ is the average document length across all clinical guidelines.
- $k_1 = 1.5$ controls term-frequency saturation non-linearity.
- $b = 0.75$ controls document length normalization penalty.
- $\text{IDF}(q_i)$ is the Robertson-Spärck Jones Inverse Document Frequency with smoothing:
  $$\text{IDF}(q_i) = \ln\left(1 + \frac{|\mathcal{C}| - n(q_i) + 0.5}{n(q_i) + 0.5}\right)$$
  where $|\mathcal{C}|$ is the total number of guidelines in the corpus and $n(q_i)$ is the number of guidelines containing query term $q_i$.

---

### 4.2 Dense Semantic Vectorization: Sentence-Transformer MiniLM
For semantic retrieval, text queries and guideline documents are encoded using a pre-trained distilled Transformer encoder (`all-MiniLM-L6-v2`):
1. Input text string $T$ is tokenized into WordPiece tokens $(t_1, t_2, \dots, t_L)$ with special delimiter tokens:
   $$T_{\text{tok}} = (\text{[CLS]}, t_1, t_2, \dots, t_{L-2}, \text{[SEP]})$$
2. Token embeddings pass through 6 transformer encoder layers, yielding contextual output vectors $\mathbf{H} \in \mathbb{R}^{L \times d}$ ($d = 384$):
   $$\mathbf{h}_k = \text{Encoder}(T_{\text{tok}})_k, \quad k \in \{1, \dots, L\}$$
3. **Mean Pooling:** To capture document-level semantics across all non-padding tokens, attention-weighted average pooling is applied:
   $$\mathbf{e}_{\text{dense}} = \frac{\sum_{k=1}^L m_k \mathbf{h}_k}{\sum_{k=1}^L m_k} \in \mathbb{R}^{384}$$
   where $m_k \in \{0, 1\}$ is the attention mask indicator ($m_k = 1$ for valid tokens, $m_k = 0$ for padding tokens).
4. **Unit Normalization:**
   $$\tilde{\mathbf{e}}_{\text{dense}} = \frac{\mathbf{e}_{\text{dense}}}{\|\mathbf{e}_{\text{dense}}\|_2}$$

Semantic similarity between query embedding $\tilde{\mathbf{e}}_Q$ and guideline embedding $\tilde{\mathbf{e}}_D$ is evaluated via inner product:
$$\text{Score}_{\text{dense}}(D, Q) = \langle \tilde{\mathbf{e}}_Q, \tilde{\mathbf{e}}_D \rangle$$

---

### 4.3 Hybrid Rank Fusion: Reciprocal Rank Fusion (RRF)
To combine the lexical precision of BM25 (critical for specific clinical acronyms and anatomical terms) with the semantic generalization of MiniLM (critical for paraphrased symptom descriptions), ClinFusionAI combines ranked result sets using Reciprocal Rank Fusion:
$$\text{Score}_{\text{RRF}}(D) = \frac{1}{k_{\text{rrf}} + R_{\text{lex}}(D)} + \frac{1}{k_{\text{rrf}} + R_{\text{dense}}(D)}$$
where:
- $R_{\text{lex}}(D) \in \{1, 2, \dots\}$ is the integer rank position of document $D$ under BM25 retrieval.
- $R_{\text{dense}}(D) \in \{1, 2, \dots\}$ is the integer rank position of document $D$ under MiniLM retrieval.
- $k_{\text{rrf}} = 60$ is the standard smoothing constant mitigating high-rank outlier sensitivity.

Guidelines are sorted in descending order of $\text{Score}_{\text{RRF}}(D)$, and the top-$K$ ($K=3$) documents are injected into the LLM context window as grounding evidence.
