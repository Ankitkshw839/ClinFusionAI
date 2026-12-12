import os
import subprocess

html_content = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ClinFusionAI — Proposed Model Architecture & Technical Specification</title>
<style>
  @page {
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
    @top-right {
      content: "ClinFusionAI Technical Specification";
      font-size: 8pt;
      color: #64748b;
    }
    @bottom-center {
      content: "Page " counter(page) " of " counter(pages);
      font-size: 8pt;
      color: #64748b;
    }
  }

  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1e293b;
    line-height: 1.55;
    font-size: 9.5pt;
    margin: 0;
    padding: 0;
  }

  /* Headings */
  h1 {
    font-size: 20pt;
    font-weight: 800;
    color: #0f172a;
    margin: 0 0 4px 0;
    letter-spacing: -0.5px;
  }
  .subtitle {
    font-size: 11pt;
    color: #2563eb;
    font-weight: 600;
    margin-bottom: 12px;
  }
  .meta-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px 16px;
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 8px 12px;
    margin-bottom: 18px;
    font-size: 8.5pt;
    color: #475569;
  }
  .meta-item strong {
    color: #0f172a;
  }

  h2 {
    font-size: 13pt;
    color: #1e3a8a;
    border-bottom: 1.5px solid #cbd5e1;
    padding-bottom: 4px;
    margin-top: 18px;
    margin-bottom: 8px;
    page-break-after: avoid;
    font-weight: 700;
  }
  h3 {
    font-size: 10.5pt;
    color: #0f766e;
    margin-top: 12px;
    margin-bottom: 4px;
    page-break-after: avoid;
    font-weight: 700;
  }

  p {
    margin: 0 0 7px 0;
    text-align: justify;
  }

  /* Callout Boxes */
  .callout {
    border-left: 4px solid #3b82f6;
    background-color: #eff6ff;
    padding: 8px 12px;
    border-radius: 0 6px 6px 0;
    margin: 8px 0 12px 0;
    font-size: 9pt;
    page-break-inside: avoid;
  }
  .callout.warning {
    border-left-color: #ef4444;
    background-color: #fef2f2;
  }
  .callout.success {
    border-left-color: #10b981;
    background-color: #ecfdf5;
  }
  .callout-title {
    font-weight: 700;
    color: #1e3a8a;
    margin-bottom: 3px;
    font-size: 9pt;
  }
  .callout.warning .callout-title {
    color: #b91c1c;
  }
  .callout.success .callout-title {
    color: #047857;
  }

  /* Math Blocks */
  .math-block {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 7px 12px;
    margin: 6px 0 10px 0;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 10pt;
    color: #0f172a;
    text-align: center;
    page-break-inside: avoid;
  }
  .math-inline {
    font-family: "Cambria Math", "Times New Roman", serif;
    font-style: italic;
    color: #0f172a;
  }

  /* Tables */
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px 0;
    font-size: 8.5pt;
    page-break-inside: avoid;
  }
  th {
    background-color: #1e3a8a;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 6px 8px;
    border: 1px solid #1e3a8a;
  }
  td {
    padding: 5px 8px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }
  tr:nth-child(even) {
    background-color: #f8fafc;
  }

  /* SVG Diagram Container */
  .diagram-container {
    text-align: center;
    margin: 12px 0 16px 0;
    page-break-inside: avoid;
  }

  /* Lists */
  ul, ol {
    margin: 0 0 8px 0;
    padding-left: 20px;
  }
  li {
    margin-bottom: 3px;
  }

  /* Badges */
  .badge {
    display: inline-block;
    padding: 2px 7px;
    font-size: 7.5pt;
    font-weight: 700;
    border-radius: 4px;
    background-color: #e2e8f0;
    color: #334155;
    margin-right: 4px;
  }
  .badge.primary { background-color: #dbeafe; color: #1e40af; }
  .badge.teal { background-color: #ccfbf1; color: #0f766e; }
  .badge.amber { background-color: #fef3c7; color: #92400e; }
  .badge.red { background-color: #fee2e2; color: #991b1b; }

  .page-break {
    page-break-before: always;
  }

  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin: 8px 0;
    page-break-inside: avoid;
  }
  .card {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 8px 10px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
  }
  .card-title {
    font-weight: 700;
    font-size: 9pt;
    color: #1e3a8a;
    margin-bottom: 4px;
    border-bottom: 1px solid #f1f5f9;
    padding-bottom: 3px;
  }
</style>
</head>
<body>

<!-- TITLE SECTION -->
<h1>ClinFusionAI — Proposed Model Architecture</h1>
<div class="subtitle">An Integrated Multi-Modal Framework for Chest Radiography Classification, Visual Retrieval, and Evidence-Constrained Clinical Reporting</div>

<div class="meta-bar">
  <div class="meta-item"><strong>Document ID:</strong> CF-DOC-TECH-01</div>
  <div class="meta-item"><strong>Classification:</strong> Research Prototype Specification</div>
  <div class="meta-item"><strong>Target Domain:</strong> Cardiothoracic Imaging & Diagnostic AI</div>
  <div class="meta-item"><strong>Version:</strong> 2.0 (Post-Audit Edition)</div>
</div>

<!-- EXECUTIVE SUMMARY -->
<h2>1. Executive Summary & Core Philosophy</h2>
<p>
  <strong>ClinFusionAI</strong> is an integrated, modular artificial intelligence decision-support platform engineered for the automated interpretation of chest radiographs (CXR). In conventional medical imaging research, artificial intelligence models are typically deployed as standalone, isolated "black-box" classifiers that output a single scalar probability. Such models fail to support real-world radiological workflows, which demand corroborating evidence, comparative historical cases, and grounded textual rationales.
</p>
<p>
  To overcome these limitations, the <strong>ClinFusionAI proposed model</strong> introduces an end-to-end, four-tier architecture combining:
</p>
<ul>
  <li><strong>Computer Vision Backbone:</strong> Tri-class diagnostic classification (Normal, Non-COVID Pneumonia, COVID-19) benchmarking Vision Transformers (Swin-Tiny) against densely connected CNNs (DenseNet121).</li>
  <li><strong>Visual Similarity Engine (CBMIR):</strong> High-dimensional vector space retrieval via FAISS IndexFlatIP to surface visually and pathologically verified historical cases from a 6,000-image training gallery.</li>
  <li><strong>Visual Saliency & Explainability:</strong> Gradient-weighted Class Activation Mapping (Grad-CAM) to localize spatial lung opacities and infiltrates.</li>
  <li><strong>Evidence-Constrained Medical RAG:</strong> Hybrid document retrieval (BM25Okapi + MiniLM bi-encoder via Reciprocal Rank Fusion) coupled with a 4-bit quantized local Large Language Model (Qwen2.5-1.5B-Instruct) to generate grounded diagnostic reports with mandatory inline citations and abstention logic.</li>
</ul>

<!-- ARCHITECTURE FLOWCHART -->
<h2>2. End-to-End System Architecture Pipeline</h2>
<div class="diagram-container">
<svg width="100%" height="230" viewBox="0 0 760 230" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:sans-serif;">
  <defs>
    <filter id="shadow" x="-5%" y="-5%" width="110%" height="115%">
      <feDropShadow dx="0" dy="1.5" stdDeviation="1.5" flood-color="#000000" flood-opacity="0.08"/>
    </filter>
    <marker id="arrow" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 8 5 L 0 9 z" fill="#475569"/>
    </marker>
  </defs>

  <!-- Input Radiograph -->
  <rect x="10" y="80" width="105" height="65" rx="6" fill="#f8fafc" stroke="#3b82f6" stroke-width="1.8" filter="url(#shadow)"/>
  <text x="62" y="105" font-size="9.5" font-weight="bold" fill="#0f172a" text-anchor="middle">Input CXR Image</text>
  <text x="62" y="122" font-size="8" fill="#64748b" text-anchor="middle">224×224 Grayscale/RGB</text>
  <text x="62" y="134" font-size="7.5" fill="#2563eb" text-anchor="middle">CLAHE Standardized</text>

  <!-- Arrow to Backbone -->
  <line x1="115" y1="112" x2="148" y2="112" stroke="#475569" stroke-width="1.6" marker-end="url(#arrow)"/>

  <!-- Backbone -->
  <rect x="150" y="55" width="145" height="115" rx="8" fill="#eff6ff" stroke="#1d4ed8" stroke-width="2" filter="url(#shadow)"/>
  <text x="222" y="78" font-size="10.5" font-weight="bold" fill="#1e3a8a" text-anchor="middle">Vision Backbone</text>
  <text x="222" y="96" font-size="8.5" font-weight="bold" fill="#2563eb" text-anchor="middle">Swin-Tiny / DenseNet121</text>
  <line x1="165" y1="104" x2="280" y2="104" stroke="#bfdbfe" stroke-width="1"/>
  <text x="222" y="120" font-size="8" fill="#334155" text-anchor="middle">• W-MSA / SW-MSA Attention</text>
  <text x="222" y="136" font-size="8" fill="#334155" text-anchor="middle">• Hierarchical Patch Merging</text>
  <text x="222" y="152" font-size="8" fill="#334155" text-anchor="middle">• Penultimate Pool (768-D)</text>

  <!-- Branch Arrows from Backbone -->
  <!-- 1. Upper branch to Grad-CAM -->
  <path d="M 295 85 L 340 40" fill="none" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow)"/>
  <!-- 2. Middle branch to Softmax -->
  <line x1="295" y1="112" x2="338" y2="112" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow)"/>
  <!-- 3. Lower branch to FAISS CBMIR -->
  <path d="M 295 140 L 340 185" fill="none" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow)"/>

  <!-- Grad-CAM Module -->
  <rect x="342" y="15" width="130" height="50" rx="5" fill="#fdf4ff" stroke="#a855f7" stroke-width="1.5" filter="url(#shadow)"/>
  <text x="407" y="35" font-size="9" font-weight="bold" fill="#7e22ce" text-anchor="middle">Grad-CAM XAI</text>
  <text x="407" y="50" font-size="7.5" fill="#4b5563" text-anchor="middle">Penultimate Spatial Saliency</text>

  <!-- Classification Logits -->
  <rect x="340" y="87" width="135" height="52" rx="5" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5" filter="url(#shadow)"/>
  <text x="407" y="106" font-size="9" font-weight="bold" fill="#15803d" text-anchor="middle">Softmax Classification</text>
  <text x="407" y="122" font-size="7.5" fill="#374151" text-anchor="middle">Normal | Pneumonia | COVID-19</text>

  <!-- FAISS Retrieval -->
  <rect x="342" y="160" width="130" height="52" rx="5" fill="#fefce8" stroke="#ca8a04" stroke-width="1.5" filter="url(#shadow)"/>
  <text x="407" y="179" font-size="9" font-weight="bold" fill="#a16207" text-anchor="middle">FAISS CBMIR</text>
  <text x="407" y="195" font-size="7.5" fill="#4b5563" text-anchor="middle">L2-Normalized Inner Product</text>

  <!-- Arrow from Softmax & FAISS to RAG Engine -->
  <path d="M 475 112 L 518 112" fill="none" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow)"/>
  <path d="M 472 185 L 500 185 L 500 128 L 518 128" fill="none" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow)"/>

  <!-- Knowledge Corpus feeding RAG from bottom -->
  <rect x="520" y="180" width="105" height="42" rx="5" fill="#f8fafc" stroke="#94a3b8" stroke-dasharray="3,3" stroke-width="1.2"/>
  <text x="572" y="197" font-size="8" font-weight="bold" fill="#475569" text-anchor="middle">Medical Corpus</text>
  <text x="572" y="210" font-size="7" fill="#64748b" text-anchor="middle">CDC / WHO / NIH Guidelines</text>
  <path d="M 572 180 L 572 145" fill="none" stroke="#94a3b8" stroke-width="1.3" marker-end="url(#arrow)"/>

  <!-- RAG Engine -->
  <rect x="520" y="80" width="105" height="65" rx="6" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.6" filter="url(#shadow)"/>
  <text x="572" y="101" font-size="9" font-weight="bold" fill="#0f766e" text-anchor="middle">Hybrid RAG</text>
  <text x="572" y="117" font-size="7.5" fill="#334155" text-anchor="middle">BM25 + MiniLM</text>
  <text x="572" y="131" font-size="7" fill="#0d9488" text-anchor="middle">RRF Rank Fusion</text>

  <!-- Arrow to LLM -->
  <line x1="625" y1="112" x2="648" y2="112" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow)"/>

  <!-- Generative LLM & Output -->
  <rect x="650" y="60" width="105" height="105" rx="6" fill="#fdf2f8" stroke="#db2777" stroke-width="1.8" filter="url(#shadow)"/>
  <text x="702" y="82" font-size="9" font-weight="bold" fill="#9d174d" text-anchor="middle">Qwen2.5-1.5B</text>
  <text x="702" y="96" font-size="7.5" fill="#be185d" text-anchor="middle">4-Bit Quantized NF4</text>
  <line x1="660" y1="104" x2="745" y2="104" stroke="#fbcfe8" stroke-width="1"/>
  <text x="702" y="120" font-size="7.5" font-weight="bold" fill="#0f172a" text-anchor="middle">Grounded Report</text>
  <text x="702" y="134" font-size="7" fill="#475569" text-anchor="middle">• Inline Citations</text>
  <text x="702" y="148" font-size="7" fill="#475569" text-anchor="middle">• Explicit Abstention</text>
</svg>
</div>

<!-- MODULE SPECIFICATIONS -->
<h2>3. Detailed Technical Formulation of Modules</h2>

<h3>3.1 Module 1: Swin-Tiny Hierarchical Vision Transformer</h3>
<p>
  Given an input radiograph <span class="math-inline">X &isin; R<sup>224 &times; 224 &times; 3</sup></span>, the image is first partitioned into non-overlapping spatial patches of size <span class="math-inline">P &times; P</span> (<span class="math-inline">P = 4</span>), yielding <span class="math-inline">(224/4) &times; (224/4) = 56 &times; 56 = 3,136</span> tokens. A linear projection maps each 48-dimensional raw patch to channel dimension <span class="math-inline">C<sub>0</sub> = 96</span>:
</p>
<div class="math-block">
  z<sub>0</sub> = LinearEmbedding(Flatten(Patches(X))) &isin; R<sup>3136 &times; 96</sup>
</div>
<p>
  <strong>Shifted Window Self-Attention (W-MSA & SW-MSA):</strong> To retain linear computational complexity with respect to image resolution, self-attention is computed within local non-overlapping windows of size <span class="math-inline">M &times; M</span> (<span class="math-inline">M = 7</span>):
</p>
<div class="math-block">
  Attention(Q, K, V) = Softmax( (Q K<sup>T</sup>) / &radic;d<sub>k</sub> + B ) V
</div>
<p>
  where <span class="math-inline">B &isin; R<sup>M<sup>2</sup> &times; M<sup>2</sup></sup></span> represents learnable relative position bias. Consecutive Swin Transformer blocks alternate between standard window partitioning (<span class="math-inline">W\text{-MSA}</span>) and shifted window partitioning (<span class="math-inline">SW\text{-MSA}</span> shifted by <span class="math-inline">(&lfloor;M/2&rfloor;, &lfloor;M/2&rfloor;) = (3, 3)</span> tokens) to facilitate cross-window receptive field propagation without quadratic memory explosion.
</p>
<p>
  <strong>Hierarchical Patch Merging:</strong> Across four stages, spatial resolution is iteratively halved while channel capacity is doubled:
  <strong>Stage 1:</strong> 56&times;56, C=96 &rarr; 
  <strong>Stage 2:</strong> 28&times;28, 2C=192 &rarr; 
  <strong>Stage 3:</strong> 14&times;14, 4C=384 &rarr; 
  <strong>Stage 4:</strong> 7&times;7, 8C=768. 
  Global spatial average pooling across the final 49 tokens produces the penultimate feature vector:
</p>
<div class="math-block">
  f<sub>swin</sub> = (1 / 49) &sum;<sub>i=1</sub><sup>49</sup> z<sub>4, i</sub> &isin; R<sup>768</sup>
</div>

<div class="page-break"></div>

<h3>3.2 Module 2: Visual Content-Based Medical Image Retrieval (CBMIR)</h3>
<p>
  To provide comparative visual case evidence, the model maps CXRs into an indexed metric vector space. Given raw feature vector <span class="math-inline">v &isin; R<sup>D</sup></span> (D=768 for Swin-Tiny, D=1024 for DenseNet121):
</p>
<div class="math-block">
  ||v||<sub>2</sub> = &radic;( &sum;<sub>k=1</sub><sup>D</sup> v<sub>k</sub><sup>2</sup> ) &nbsp;&implies;&nbsp; 
  v&#771; = v / max(||v||<sub>2</sub>, &epsilon;) &nbsp;&isin;&nbsp; S<sup>D-1</sup>
</div>
<p>
  <strong>Equivalence of FAISS Inner Product and Cosine Similarity:</strong>
  FAISS implements similarity search via <code>IndexFlatIP</code>:
</p>
<div class="math-block">
  S<sub>IP</sub>(u&#771;, v&#771;) = &sum;<sub>k=1</sub><sup>D</sup> u&#771;<sub>k</sub> v&#771;<sub>k</sub> = 
  &sum;<sub>k=1</sub><sup>D</sup> ( u<sub>k</sub> / ||u||<sub>2</sub> ) ( v<sub>k</sub> / ||v||<sub>2</sub> ) = 
  ( u &middot; v ) / ( ||u||<sub>2</sub> ||v||<sub>2</sub> ) = S<sub>cos</sub>(u, v)
</div>
<p>
  <strong>Computational Benefit:</strong> On the unit hypersphere, Euclidean distance is monotonically related to inner product: <span class="math-inline">d<sub>E</sub><sup>2</sup>(u&#771;, v&#771;) = 2(1 - S<sub>cos</sub>(u, v))</span>. Pre-normalizing embeddings enables the retrieval index to execute high-throughput BLAS Level-3 General Matrix Multiplications (GEMM) with zero online square-root latency.
</p>

<h3>3.3 Module 3: Explainable AI via Grad-CAM</h3>
<p>
  Visual saliency heatmaps are generated by calculating the gradient of the winning class score <span class="math-inline">y<sup>c</sup></span> with respect to the penultimate feature activation maps <span class="math-inline">A<sup>k</sup></span>:
</p>
<div class="math-block">
  &alpha;<sub>k</sub><sup>c</sup> = (1 / Z) &sum;<sub>i</sub> &sum;<sub>j</sub> ( &part; y<sup>c</sup> / &part; A<sub>i,j</sub><sup>k</sup> ), &emsp;
  L<sub>Grad-CAM</sub><sup>c</sup> = ReLU( &sum;<sub>k</sub> &alpha;<sub>k</sub><sup>c</sup> A<sup>k</sup> )
</div>
<p>
  The resulting spatial heatmap is bilinearly upsampled to the original image dimensions and overlaid on the radiograph to reveal the focal activation zones.
</p>

<h3>3.4 Module 4: Hybrid Medical Document Retrieval Engine</h3>
<p>
  To prevent hallucinations and supply verified diagnostic context, ClinFusionAI executes a two-stage hybrid search across a corpus of authoritative medical guidelines (WHO, CDC, NIH, radiology reference textbooks):
</p>
<div class="grid-2">
  <div class="card">
    <div class="card-title">Lexical Matching (BM25Okapi)</div>
    <p style="font-size:8pt; margin:0;">
      Score<sub>BM25</sub>(D, Q) = &sum;<sub>i=1</sub><sup>m</sup> IDF(q<sub>i</sub>) &middot; [ f(q<sub>i</sub>, D)(k<sub>1</sub> + 1) ] / [ f(q<sub>i</sub>, D) + k<sub>1</sub>(1 - b + b |D| / avgdl) ]<br>
      <em>Captures exact anatomical keywords, acronyms, and terminology (k<sub>1</sub>=1.5, b=0.75).</em>
    </p>
  </div>
  <div class="card">
    <div class="card-title">Dense Semantic Search (all-MiniLM-L6-v2)</div>
    <p style="font-size:8pt; margin:0;">
      Score<sub>dense</sub>(D, Q) = &lang; e&#771;<sub>Q</sub>, e&#771;<sub>D</sub> &rang;<br>
      where e = MeanPooling(Transformer(T)) / ||e||<sub>2</sub> &isin; R<sup>384</sup>.<br>
      <em>Captures semantic intent and clinical symptom paraphrasing.</em>
    </p>
  </div>
</div>
<p>
  <strong>Reciprocal Rank Fusion (RRF):</strong> The two retrieved lists are combined using RRF with parameter <span class="math-inline">k = 60</span>:
</p>
<div class="math-block">
  Score<sub>RRF</sub>(D) = 1 / (60 + R<sub>lex</sub>(D)) + 1 / (60 + R<sub>dense</sub>(D))
</div>

<h3>3.5 Module 5: Evidence-Constrained Generative Reporting (LLM)</h3>
<p>
  The top-3 retrieved guideline passages, predicted class probabilities, and top retrieved visual case similarities are injected into <strong>Qwen2.5-1.5B-Instruct</strong> (quantized to 4-bit NormalFloat using <code>BitsAndBytes</code>). 
  The LLM prompt strictly enforces:
</p>
<ul>
  <li><strong>Mandatory Inline Citations:</strong> Every assertion regarding disease pathology, radiological features, or recommended management must cite the specific retrieved passage ID (e.g., <code>[CDC-COVID-P2]</code>).</li>
  <li><strong>Explicit Abstention Protocol:</strong> If the clinical query cannot be definitively answered from the retrieved context, the model is instructed to output an explicit refusal rather than guessing. In quantitative audits, this reduced unsupported claims from 60.87% to 13.04%.</li>
</ul>

<!-- EXPERIMENTAL RESULTS -->
<h2>4. Empirical Performance Benchmarks (Internal Test Cohort, N = 4,828)</h2>
<p>
  The vision models were trained on 21,676 chest radiographs, validated on 4,672, and evaluated on an independent internal test cohort of 4,828 radiographs (3,221 Normal, 979 Non-COVID Pneumonia, 628 COVID-19) across three random initialization seeds.
</p>

<table>
  <thead>
    <tr>
      <th>Model Architecture</th>
      <th>Params</th>
      <th>Latency (B=1)</th>
      <th>Macro-F1 [95% Bootstrap CI]</th>
      <th>Precision</th>
      <th>Recall</th>
      <th>ROC-AUC</th>
      <th>Pneumonia F1</th>
      <th>COVID-19 F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Swin-Tiny (ViT)</strong></td>
      <td>27.52M</td>
      <td>19.56 ms</td>
      <td><strong>81.01%</strong> [79.90, 82.09]</td>
      <td><strong>80.39%</strong></td>
      <td><strong>82.59%</strong></td>
      <td><strong>0.9308</strong></td>
      <td><strong>63.85%</strong></td>
      <td>94.09%</td>
    </tr>
    <tr>
      <td><strong>DenseNet121 (CNN)</strong></td>
      <td>6.96M</td>
      <td>29.46 ms</td>
      <td>79.16% [78.01, 80.27]</td>
      <td>78.73%</td>
      <td>80.44%</td>
      <td>0.9167</td>
      <td>60.12%</td>
      <td><strong>94.66%</strong></td>
    </tr>
    <tr>
      <td><strong>ResNet50 (CNN)</strong></td>
      <td>23.51M</td>
      <td>12.82 ms</td>
      <td>77.83% [76.66, 78.98]</td>
      <td>77.76%</td>
      <td>80.39%</td>
      <td>0.9152</td>
      <td>57.23%</td>
      <td>90.64%</td>
    </tr>
    <tr>
      <td><strong>EfficientNet-B0</strong></td>
      <td>4.01M</td>
      <td>17.46 ms</td>
      <td>76.79% [75.60, 77.92]</td>
      <td>75.87%</td>
      <td>79.24%</td>
      <td>0.8951</td>
      <td>55.63%</td>
      <td>92.19%</td>
    </tr>
  </tbody>
</table>

<div class="page-break"></div>

<h2>5. Critical Empirical Findings & Safety Boundaries</h2>

<div class="callout">
  <div class="callout-title">Finding 1: Statistical Parity Between Vision Transformers and CNNs</div>
  While Swin-Tiny achieved a nominally higher multi-seed macro-F1 (80.42% vs 79.72%), the difference of +0.70% is <strong>not statistically significant</strong> (paired Student's t-test p = 0.4402; Holm-adjusted McNemar p = 0.1168). Furthermore, DenseNet121 achieved this parity with <strong>almost 4&times; fewer parameters</strong> (6.96M vs 27.52M).
</div>

<div class="callout success">
  <div class="callout-title">Finding 2: DenseNet121 Outperforms Swin-Tiny in Visual Case Retrieval</div>
  In Content-Based Medical Image Retrieval (evaluating 600 queries against 6,000 gallery images), DenseNet121 significantly outperformed Swin-Tiny:
  <br>&bull; <strong>Precision@1:</strong> DenseNet121 = <strong>69.17%</strong> vs Swin-Tiny = <strong>61.67%</strong> (+7.50%, p = 0.0008).
  <br>&bull; <strong>Mean Average Precision (mAP):</strong> DenseNet121 = <strong>0.5699</strong> vs Swin-Tiny = <strong>0.5186</strong> (+0.0513, p = 0.0002).
  <br>The continuous feature reuse of DenseNet's dense connectivity preserves low-level textural representations vital for radiographic similarity.
</div>

<div class="callout warning">
  <div class="callout-title">Finding 3: Saliency Map Localization Limits (Pointing Game Audit)</div>
  Evaluation of Grad-CAM heatmaps against 942 RSNA test radiographs with 1,513 radiologist-annotated pneumonia bounding boxes revealed that <strong>>73% of maximum activation peaks fell completely outside expert boxes</strong>:
  <br>&bull; Pointing Game Hit Rate: Swin-Tiny = 26.11%, DenseNet121 = 22.19%.
  <br>&bull; Energy inside ground-truth box: DenseNet121 = 21.51%, Swin-Tiny = 14.23%.
  <br>This demonstrates that coarse 7&times;7 feature grid upsampling causes diffuse gradient spread; Grad-CAM must never be interpreted as an automated lesion segmentation tool.
</div>

<div class="callout warning">
  <div class="callout-title">Finding 4: Downstream Cascading Errors & External Validation Collapse</div>
  <strong>Error Cascading:</strong> Naive pipeline integration allows upstream vision classification errors to unconditionally propagate into downstream reports. When an image is misclassified, the LLM hallucinates a highly fluent, guideline-supported clinical justification for a pathology that is not present.
  <br><strong>External Domain Shift:</strong> When tested on a locked external cohort (N=842, Kermany pediatric dataset), classification accuracy collapsed catastrophically to <strong>38.12%</strong> for Swin-Tiny and <strong>30.64%</strong> for DenseNet121. This collapse was driven by source-site shortcut learning and anatomical differences between adult and pediatric thoracic cages.
</div>

<!-- TECHNICAL SPECIFICATIONS SUMMARY -->
<h2>6. Comprehensive System Specifications</h2>
<table>
  <thead>
    <tr>
      <th>System Dimension</th>
      <th>Technical Specification & Configuration</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Input Preprocessing</strong></td>
      <td>Grayscale &rarr; 3-channel replicate &rarr; Aspect-preserving letterbox pad (fill=0) &rarr; 224&times;224 bicubic downsample &rarr; CLAHE (clip=2.0, grid=8&times;8) &rarr; ImageNet normalization</td>
    </tr>
    <tr>
      <td><strong>Candidate Backbones</strong></td>
      <td>Swin-Tiny (27.52M params, 768-D) &bull; DenseNet121 (6.96M params, 1024-D) &bull; ResNet50 &bull; EfficientNet-B0</td>
    </tr>
    <tr>
      <td><strong>Vector Index Engine</strong></td>
      <td>FAISS IndexFlatIP (Inner Product) on L2-normalized feature embeddings (dimension 768 / 1024)</td>
    </tr>
    <tr>
      <td><strong>Explainability Layer</strong></td>
      <td>Grad-CAM targeting <code>backbone.layers.3.blocks.1.norm2</code> (Swin) or <code>backbone.features.denseblock4</code> (DenseNet)</td>
    </tr>
    <tr>
      <td><strong>Text Retrieval Engine</strong></td>
      <td>Hybrid BM25Okapi (k1=1.5, b=0.75) + Sentence-Transformers all-MiniLM-L6-v2 (384-D) via Reciprocal Rank Fusion (k=60)</td>
    </tr>
    <tr>
      <td><strong>Generative LLM</strong></td>
      <td>Qwen2.5-1.5B-Instruct, 4-bit NF4 quantized with BitsAndBytes, max context 2048 tokens</td>
    </tr>
    <tr>
      <td><strong>Deployment Boundary</strong></td>
      <td>Experimental Research Prototype / Decision-Support Only (Not cleared for standalone clinical diagnosis)</td>
    </tr>
  </tbody>
</table>

<div style="margin-top: 18px; font-size: 8pt; color: #64748b; text-align: center; border-top: 1px solid #e2e8f0; padding-top: 6px;">
  ClinFusionAI Multi-Modal Research Platform &bull; Document CF-DOC-TECH-01 &bull; Generated from Experimental Codebase & Audits
</div>

</body>
</html>
"""

html_path = r"D:\ClinFusionAI\docs\ClinFusionAI_Proposed_Model_Explanation.html"
pdf_docs_path = r"D:\ClinFusionAI\docs\ClinFusionAI_Proposed_Model_Explanation.pdf"
pdf_root_path = r"D:\ClinFusionAI\ClinFusionAI_Proposed_Model_Explanation.pdf"

os.makedirs(os.path.dirname(html_path), exist_ok=True)

with open(html_path, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"HTML written to {html_path}")

chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
cmd = [
    chrome_path,
    "--headless=new",
    "--disable-gpu",
    "--no-pdf-header-footer",
    f"--print-to-pdf={pdf_docs_path}",
    html_path
]

res = subprocess.run(cmd, capture_output=True, text=True)
print("Chrome return code:", res.returncode)
print("Chrome stdout:", res.stdout)
print("Chrome stderr:", res.stderr)

if os.path.exists(pdf_docs_path):
    size = os.path.getsize(pdf_docs_path)
    print(f"PDF successfully created at {pdf_docs_path} ({size} bytes)")
    # Also copy to root for easy user discovery
    import shutil
    shutil.copyfile(pdf_docs_path, pdf_root_path)
    print(f"PDF also copied to root at {pdf_root_path}")
else:
    print("Error: PDF was not created.")
