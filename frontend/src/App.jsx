import React, { useState, useRef } from 'react';
import {
  UploadCloud, Activity, Zap, FileText, Search,
  AlertTriangle, CheckCircle2, Globe, Eye, Brain,
  Database, BookOpen, Cpu, Wifi, ExternalLink
} from 'lucide-react';
import './index.css';

/* ─── Pipeline step definitions ─── */
const PIPELINE_STEPS = [
  { id: 'upload',    label: 'Uploading X-Ray',                 icon: UploadCloud },
  { id: 'vision',    label: 'Swin-Tiny Vision Model',          icon: Eye         },
  { id: 'xai',       label: 'Generating Grad-CAM Heatmap',     icon: Brain       },
  { id: 'retrieval', label: 'Searching External Case Database', icon: Globe,  isSearch: true },
  { id: 'rag',       label: 'Searching Medical Knowledge Base', icon: Globe,  isSearch: true },
  { id: 'llm',       label: 'Generating Clinical Summary',     icon: Cpu         },
];

/* ─── Clinical Report Formatter (Removes ###, ***, and formats sections) ─── */
function ClinicalReportViewer({ reportText }) {
  if (!reportText) return null;

  // 1. Thoroughly remove all markdown symbols: #, *, horizontal rules, and redundant titles
  const clean = reportText
    .replace(/^#{1,6}\s*/gm, '')             // remove ###, ####
    .replace(/\*{1,3}/g, '')                 // remove all asterisks (***, **, *)
    .replace(/^[-—_]{3,}\s*$/gm, '')         // remove horizontal lines ---
    .replace(/^\s*Clinical Radiology Report\s*:?/i, '')
    .trim();

  // 2. Identify sections
  const sectionDefs = [
    { title: 'Radiographic Findings', pattern: /(?:^|\n)(?:\d+\.\s*)?Radiographic Findings\s*:?/i, color: 'var(--bh-blue)' },
    { title: 'Model Diagnostic Reasoning', pattern: /(?:^|\n)(?:\d+\.\s*)?Model (?:Diagnostic )?Reasoning\s*:?/i, color: 'var(--bh-red)' },
    { title: 'External Clinical Registry Correlation', pattern: /(?:^|\n)(?:\d+\.\s*)?(?:External (?:Clinical )?Registry Correlation|External Validation)\s*:?/i, color: 'var(--bh-yellow)' },
    { title: 'Clinical Impression', pattern: /(?:^|\n)(?:\d+\.\s*)?Impression\s*:?/i, color: 'var(--bh-black)', isImpression: true }
  ];

  let matches = [];
  sectionDefs.forEach(sec => {
    const m = clean.match(sec.pattern);
    if (m && m.index !== undefined) {
      matches.push({
        title: sec.title,
        color: sec.color,
        isImpression: sec.isImpression,
        index: m.index,
        length: m[0].length
      });
    }
  });

  matches.sort((a, b) => a.index - b.index);

  if (matches.length > 0) {
    const parsedSections = [];
    for (let i = 0; i < matches.length; i++) {
      const cur = matches[i];
      const nxt = matches[i + 1];
      const start = cur.index + cur.length;
      const end = nxt ? nxt.index : clean.length;
      const content = clean.substring(start, end).trim();
      parsedSections.push({
        title: cur.title,
        color: cur.color,
        isImpression: cur.isImpression,
        content: content
      });
    }

    return (
      <div className="report-container">
        {parsedSections.map((sec, idx) => {
          if (sec.isImpression) {
            return (
              <div key={idx} className="report-impression-box">
                <div className="report-impression-tag">
                  <span className="bh-dot" />
                  {sec.title}
                </div>
                <p className="report-impression-body">{sec.content}</p>
              </div>
            );
          }

          return (
            <div key={idx} className="report-section-block">
              <div className="report-section-header" style={{ borderLeftColor: sec.color }}>
                <span className="report-section-num">0{idx + 1}</span>
                <span className="report-section-title">{sec.title}</span>
              </div>
              <p className="report-section-body">{sec.content}</p>
            </div>
          );
        })}
      </div>
    );
  }

  // Fallback: clean paragraph renderer
  const paragraphs = clean.split(/\n\s*\n/).map(p => p.trim()).filter(Boolean);
  return (
    <div className="report-container">
      {paragraphs.map((p, idx) => (
        <p key={idx} className="report-paragraph">{p}</p>
      ))}
    </div>
  );
}

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [currentStep, setCurrentStep] = useState(-1);
  const fileInputRef = useRef(null);

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      const f = e.target.files[0];
      setFile(f);
      setPreview(URL.createObjectURL(f));
      setResults(null);
      setError(null);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const f = e.dataTransfer.files[0];
      setFile(f);
      setPreview(URL.createObjectURL(f));
      setResults(null);
      setError(null);
    }
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setCurrentStep(0);

    const formData = new FormData();
    formData.append('file', file);

    let stepIdx = 0;
    const stepInterval = setInterval(() => {
      stepIdx++;
      if (stepIdx < PIPELINE_STEPS.length) setCurrentStep(stepIdx);
    }, 1800);

    try {
      const response = await fetch('http://127.0.0.1:8000/analyze', {
        method: 'POST',
        body: formData,
      });

      clearInterval(stepInterval);
      setCurrentStep(PIPELINE_STEPS.length);

      if (!response.ok) throw new Error(`Analysis failed: ${response.statusText}`);

      const data = await response.json();
      setTimeout(() => {
        setResults(data.data);
        setLoading(false);
        setCurrentStep(-1);
      }, 500);
    } catch (err) {
      clearInterval(stepInterval);
      console.error(err);
      setError('Failed to reach the AI Backend. Ensure the server is running on port 8000.');
      setLoading(false);
      setCurrentStep(-1);
    }
  };

  const resetAll = () => {
    setResults(null);
    setPreview(null);
    setFile(null);
    setError(null);
  };

  return (
    <div className="app-container">

      {/* ═══ HEADER ═══ */}
      <header className="app-header">
        <div className="header-block-red" />
        <div className="header-block-yellow" />
        <div className="header-content">
          <div>
            <h1 className="title">Clin<span>Fusion</span> AI</h1>
            <p className="subtitle">Multimodal Chest X-Ray Analysis</p>
          </div>
        </div>
        <div className="header-block-blue" />
      </header>

      {/* ═══ CLINICAL SAFETY & ETHICAL DISCLAIMER ═══ */}
      <div className="disclaimer-banner" style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', padding: '0.85rem 1.25rem', background: '#FEF3C7', border: '1px solid #F59E0B', borderRadius: '8px', color: '#92400E', margin: '1rem 0' }}>
        <AlertTriangle size={20} style={{ flexShrink: 0, color: '#D97706' }} />
        <span style={{ fontSize: '0.875rem', lineHeight: '1.4' }}>
          <strong>EXPLICIT CLINICAL SAFETY NOTICE:</strong> ClinFusionAI is an experimental clinical decision-support research system. It is strictly not an FDA-cleared or CE-marked primary diagnostic device and <strong>cannot replace board-certified radiologist judgment</strong>. All classifications, visual heatmaps, and retrieved evidence must be independently verified by a qualified medical professional prior to any clinical management.
        </span>
      </div>

      {/* ═══ UPLOAD ═══ */}
      {!results && !loading && (
        <div className="upload-section">
          <div>
            <div
              className="upload-zone"
              onDragOver={(e) => e.preventDefault()}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current.click()}
            >
              <input type="file" ref={fileInputRef} onChange={handleFileChange} accept="image/*" />
              <UploadCloud className="upload-icon" />
              {preview ? (
                <div>
                  <p style={{ fontWeight: 700, color: 'var(--bh-success)', marginBottom: '0.5rem' }}>Image Selected</p>
                  <img src={preview} alt="Preview" className="upload-preview-img" />
                </div>
              ) : (
                <>
                  <h3>Drop Chest X-Ray Here</h3>
                  <p>or click to browse files</p>
                </>
              )}
            </div>
            {preview && (
              <button className="btn-primary" onClick={handleAnalyze}>
                <Activity size={18} />
                Run Analysis Pipeline
              </button>
            )}
          </div>
        </div>
      )}

      {/* ═══ LOADING ═══ */}
      {loading && (
        <div className="loader-container">
          <h2 className="loading-title">Processing Pipeline</h2>
          <div className="pipeline-steps">
            {PIPELINE_STEPS.map((step, idx) => {
              const isDone = idx < currentStep;
              const isActive = idx === currentStep;
              return (
                <div key={step.id} className={`pipeline-step ${isDone ? 'done' : ''} ${isActive ? 'active' : ''}`}>
                  {isActive && <div className="step-spinner" />}
                  {isDone && <CheckCircle2 size={15} className="step-check" />}
                  {!isActive && !isDone && <step.icon size={15} className="step-icon" style={{ opacity: 0.3 }} />}
                  <span>{step.label}</span>
                  {isActive && step.isSearch && <span className="search-badge">Searching Web</span>}
                  {isDone && step.isSearch && <CheckCircle2 size={12} style={{ marginLeft: 'auto', color: 'var(--bh-success)' }} />}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* ═══ ERROR ═══ */}
      {error && (
        <div className="error-container">
          <AlertTriangle size={32} style={{ color: 'var(--bh-red)' }} />
          <h3>Connection Error</h3>
          <p>{error}</p>
          <button className="btn-primary" onClick={() => setError(null)} style={{ margin: '1.5rem auto 0', maxWidth: '280px' }}>
            Try Again
          </button>
        </div>
      )}

      {/* ═══ RESULTS DASHBOARD ═══ */}
      {results && (
        <div className="dashboard">

          {/* Row 1: Diagnosis + XAI */}
          <div className="dash-row-1">
            {/* Diagnosis */}
            <div className="bh-card reveal-left" style={{ animationDelay: '0.1s' }}>
              <div className="card-color-bar red" />
              <h2 className="card-title"><Zap size={16} /> Diagnosis</h2>

              <div className="prediction-box" data-severity={results.prediction !== 'Normal' ? 'high' : 'low'}>
                <div className="pred-label">Top Prediction</div>
                <div className="pred-value">{results.prediction}</div>
              </div>

              {/* All Classes Breakdown with Logits */}
              {results.predictions && (
                <div className="all-classes-container">
                  <div className="all-classes-heading">Class Predictions & Logits</div>
                  <div className="class-cards-list">
                    {results.predictions.map((p, idx) => {
                      const isTop = p.is_predicted;
                      return (
                        <div
                          key={idx}
                          className={`class-card-item ${isTop ? 'highlighted' : ''}`}
                        >
                          <div className="class-card-header">
                            <span className="class-card-name">
                              {p.class_name}
                              {isTop && <span className="top-badge">TOP</span>}
                            </span>
                            <div className="class-card-metrics">
                              <span className="class-card-prob">{(p.probability * 100).toFixed(1)}%</span>
                              <span className="class-card-logit" title="Raw logit value from Swin-Tiny head">
                                logit: {p.logit > 0 ? `+${p.logit.toFixed(3)}` : p.logit.toFixed(3)}
                              </span>
                            </div>
                          </div>
                          <div className="class-bar-bg">
                            <div
                              className={`class-bar-fill ${p.class_name === 'COVID-19' ? 'covid' : p.class_name === 'Pneumonia' ? 'pneumonia' : 'normal'}`}
                              style={{ width: `${Math.max(2, p.probability * 100)}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="meta-line">Latency: {results.processing_time_sec}s</div>
            </div>

            {/* XAI */}
            <div className="bh-card reveal-right" style={{ animationDelay: '0.25s' }}>
              <div className="card-color-bar blue" />
              <h2 className="card-title"><Eye size={16} /> Explainability (Grad-CAM)</h2>
              <div className="xai-container">
                <div className="image-preview">
                  <img src={preview} alt="Original" />
                  <div className="image-label">Original</div>
                </div>
                <div className="image-preview">
                  <img src={results.xai_image_url} alt="Heatmap" />
                  <div className="image-label">Grad-CAM</div>
                </div>
              </div>
            </div>
          </div>

          {/* Row 2: LLM Report */}
          <div className="dash-row-2">
            <div className="bh-card reveal-up" style={{ animationDelay: '0.4s' }}>
              <div className="card-color-bar yellow" />
              <h2 className="card-title"><FileText size={16} /> Clinical Summary — Qwen 2.5</h2>
              <div className="llm-report">
                <ClinicalReportViewer reportText={results.llm_report} />
              </div>
            </div>
          </div>

          {/* Row 3: Evidence + Similar Cases */}
          <div className="dash-row-3">
            {/* Evidence */}
            <div className="bh-card reveal-left" style={{ animationDelay: '0.55s' }}>
              <div className="card-color-bar yellow" />
              <h2 className="card-title"><BookOpen size={16} /> Grounded Evidence (RAG)</h2>
              <div className="rag-evidence">
                {results.retrieved_evidence.map((ev, idx) => (
                  <div key={idx} className="evidence-item reveal-up" style={{ animationDelay: `${0.65 + idx * 0.15}s` }}>
                    <div className="evidence-title">{ev.title}</div>
                    <div className="evidence-text">"{ev.text}"</div>
                    <div className="evidence-source">
                      <a
                        href={ev.url || "https://pubmed.ncbi.nlm.nih.gov/"}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="bh-link"
                        title={`Open medical literature source: ${ev.source}`}
                      >
                        <ExternalLink size={13} className="bh-link-icon" />
                        <span>{ev.source}</span>
                      </a>
                    </div>
                    <div className="evidence-score">Relevance: {(ev.relevance_score * 100).toFixed(1)}%</div>
                  </div>
                ))}
              </div>
            </div>

            {/* Similar Cases — Outsourced */}
            <div className="bh-card reveal-right" style={{ animationDelay: '0.6s' }}>
              <div className="card-color-bar red" />
              <h2 className="card-title"><Database size={16} /> Similar Cases</h2>
              <div className="ext-badge">Outsourced — External Clinical Registries</div>
              <div className="similar-cases-list">
                {results.similar_cases.map((c, idx) => (
                  <div key={idx} className="similar-case-item reveal-up" style={{ animationDelay: `${0.7 + idx * 0.15}s` }}>
                    <div className="case-header">
                      <div className="case-id">{c.case_id || c.patient_id}</div>
                      <div className="case-score">{(c.similarity * 100).toFixed(1)}%</div>
                    </div>
                    <div className="case-label">Diagnosis: {c.label}</div>
                    {c.description && <div className="case-desc">{c.description}</div>}
                    {c.source_study && (
                      <div className="case-source">
                        <a
                          href={c.source_url || "https://physionet.org/"}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="bh-link"
                          title={`Access outsourced clinical database: ${c.source_study}`}
                        >
                          <ExternalLink size={12} className="bh-link-icon" />
                          <span>{c.source_study} ({c.year}) ↗</span>
                        </a>
                      </div>
                    )}
                    {c.institution && <div className="case-institution">{c.institution}</div>}
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Clinical Governance & Decision Support Notice */}
          <div style={{ marginTop: '1.5rem', padding: '1rem', background: '#F8FAFC', border: '1px solid #CBD5E1', borderRadius: '8px', fontSize: '0.825rem', color: '#475569' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontWeight: 600, color: '#334155', marginBottom: '0.25rem' }}>
              <AlertTriangle size={15} style={{ color: '#D97706' }} />
              Ethical & Clinical Governance Statement
            </div>
            ClinFusionAI generates experimental decision-support outputs based on deep learning and multi-source literature retrieval. These automated findings are provided exclusively for academic and investigational research. They must not be used as standalone clinical diagnoses and cannot substitute for the expert visual interpretation, physical examination, and diagnostic synthesis of a qualified board-certified radiologist.
          </div>

          {/* Reset Bar */}
          <div className="reset-bar">
            <button className="btn-primary" onClick={resetAll}>
              Analyze New Image
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
