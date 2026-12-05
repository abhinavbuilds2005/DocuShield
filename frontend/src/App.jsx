import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  BarChart3,
  Check,
  Copy,
  Download,
  FileText,
  Layers,
  Loader2,
  RotateCcw,
  ShieldAlert,
  Upload,
  X,
} from 'lucide-react';
import BenchmarkModal from './components/BenchmarkModal';
import DocumentInspector from './components/DocumentInspector';

const DOC_TYPES = [
  { value: 'auto', label: 'Auto-Detect (OCR + Layout)' },
  { value: 'aadhaar', label: 'Aadhaar Card' },
  { value: 'pan', label: 'PAN Card' },
  { value: 'passport', label: 'Passport' },
  { value: 'driving_license', label: 'Driving License' },
  { value: 'voter_id', label: 'Voter ID (EPIC)' },
];

const DETECTOR_LABELS = [
  { key: 'ocr', label: 'OCR & Text' },
  { key: 'ela', label: 'ELA Recompression' },
  { key: 'copy_move', label: 'Copy-Move Clone' },
  { key: 'typography', label: 'Typography & Print' },
  { key: 'metadata', label: 'File Metadata' },
  { key: 'field_validation', label: 'Schema & Rules' },
];

const ID_FIELD_KEYS = [
  'id_number',
  'aadhaar_number',
  'passport_number',
  'pan_number',
  'licence_number',
  'driving_license_number',
  'epic_number',
  'document_number',
];

const SENSITIVE_KEY_PATTERN = /(aadhaar|pan|passport|licen|epic|id_number|document_number)/i;

function isPlaceholderValue(val) {
  if (val === null || val === undefined) return true;
  const s = String(val).trim();
  return !s || /^(not detected|not specified|n\/a|none|null|-)$/i.test(s);
}

function maskIdentifier(fieldKey, rawVal) {
  if (isPlaceholderValue(rawVal)) return '—';
  const str = String(rawVal).trim();
  if (!SENSITIVE_KEY_PATTERN.test(fieldKey)) return str;
  if (/[*•]/.test(str)) return str;
  if (str.length <= 4) return str;
  return `${'•'.repeat(Math.min(8, str.length - 4))}${str.slice(-4)}`;
}

function extractDetectedId(schemaFields) {
  if (!schemaFields || typeof schemaFields !== 'object') return null;
  const entries = Object.entries(schemaFields);
  for (const candidateKey of ID_FIELD_KEYS) {
    const match = entries.find(([k]) => k.toLowerCase() === candidateKey);
    if (match && match[1] && !isPlaceholderValue(match[1].value)) {
      return maskIdentifier(match[0], match[1].value);
    }
  }
  return null;
}

function getVerdictMeta(verdict) {
  const v = String(verdict || '').toUpperCase();
  if (v === 'AUTHENTIC') {
    return {
      label: 'Authentic (Structurally Consistent)',
      tone: 'tone-ok',
      desc: 'Forensic, typography, and schema checks passed with no tampering anomalies.',
    };
  }
  if (v === 'STRUCTURALLY_VALID_UNVERIFIED' || v === 'STRUCTURALLY VALID') {
    return {
      label: 'Structurally Valid (Unverified)',
      tone: 'tone-info',
      desc: 'Visual forensics and schema checks passed. Official issuer registry verification is not performed.',
    };
  }
  if (v === 'MANUAL_REVIEW_REQUIRED' || v === 'NEEDS REVIEW') {
    return {
      label: 'Manual Review Required',
      tone: 'tone-warn',
      desc: 'Mixed signals or degraded capture quality detected; inspect highlighted regions manually.',
    };
  }
  if (v === 'SUSPICIOUS') {
    return {
      label: 'Suspicious Signals',
      tone: 'tone-warn',
      desc: 'Multiple anomalies or validation warnings flagged across screening layers.',
    };
  }
  return {
    label: 'Likely Tampered / Invalid',
    tone: 'tone-bad',
    desc: 'Strong forensic tampering indicators or critical structural validation failures detected.',
  };
}

function tagClassForStatus(status) {
  const s = String(status || 'unknown').toLowerCase();
  if (s === 'clean') return 'tag-clean';
  if (s === 'valid') return 'tag-valid';
  if (s === 'pass' || s === 'match' || s === 'decoded_and_consistent') return 'tag-pass';
  if (s === 'weak') return 'tag-weak';
  if (s === 'info' || s === 'decoded_unverified') return 'tag-info';
  if (s === 'moderate') return 'tag-moderate';
  if (s === 'warning' || s === 'detected_not_decoded') return 'tag-warning';
  if (s === 'expired') return 'tag-expired';
  if (s === 'strong') return 'tag-strong';
  if (s === 'invalid' || s === 'mismatch' || s === 'decoded_and_mismatched') return 'tag-invalid';
  if (s === 'fail') return 'tag-fail';
  return 'tag-unknown';
}

function formatFieldLabel(key) {
  return String(key || '')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [healthStatus, setHealthStatus] = useState('checking'); // 'checking' | 'online' | 'offline'
  const [samples, setSamples] = useState([]);
  const [sampleFilter, setSampleFilter] = useState('all');
  const [sampleQuery, setSampleQuery] = useState('');

  const [docType, setDocType] = useState('auto');
  const [personImage, setPersonImage] = useState(null);
  const [personPreviewUrl, setPersonPreviewUrl] = useState('');

  const [isDragging, setIsDragging] = useState(false);
  const [screening, setScreening] = useState(false);
  const [screeningSampleId, setScreeningSampleId] = useState(null);
  const [errorMsg, setErrorMsg] = useState('');
  const [copiedRaw, setCopiedRaw] = useState(false);

  const [activeCaseName, setActiveCaseName] = useState('');
  const [casePreviewUrl, setCasePreviewUrl] = useState('');
  const [result, setResult] = useState(null);
  const [dossierTab, setDossierTab] = useState('summary');

  const [benchmarkMode, setBenchmarkMode] = useState(null);
  const [benchmarkLoading, setBenchmarkLoading] = useState(false);
  const [batchData, setBatchData] = useState(null);
  const [standardData, setStandardData] = useState(null);

  const docInputRef = useRef(null);
  const selfieInputRef = useRef(null);

  const fetchHealth = useCallback(async () => {
    try {
      const res = await fetch('/api/health', { cache: 'no-store' });
      if (!res.ok) throw new Error('Health check unavailable');
      const data = await res.json();
      setHealth(data);
      const ok = data?.status === 'ok' || data?.status === 'healthy';
      setHealthStatus(ok ? 'online' : 'offline');
      return ok;
    } catch {
      setHealth(null);
      setHealthStatus('offline');
      return false;
    }
  }, []);

  useEffect(() => {
    let active = true;
    let timerId = null;

    const loop = async () => {
      const ok = await fetchHealth();
      if (!active) return;
      timerId = setTimeout(loop, ok ? 30000 : 4000);
    };

    loop();
    return () => {
      active = false;
      if (timerId) clearTimeout(timerId);
    };
  }, [fetchHealth]);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const res = await fetch('/api/samples');
        if (!res.ok) return;
        const data = await res.json();
        if (active && Array.isArray(data.samples)) {
          setSamples(data.samples);
        }
      } catch {
        // Non-fatal: workbench still accepts uploaded documents.
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (personPreviewUrl) URL.revokeObjectURL(personPreviewUrl);
    };
  }, [personPreviewUrl]);

  useEffect(() => {
    return () => {
      if (casePreviewUrl && casePreviewUrl.startsWith('blob:')) {
        URL.revokeObjectURL(casePreviewUrl);
      }
    };
  }, [casePreviewUrl]);

  const handlePersonImageSelect = (file) => {
    if (!file) return;
    if (personPreviewUrl) URL.revokeObjectURL(personPreviewUrl);
    setPersonImage(file);
    setPersonPreviewUrl(URL.createObjectURL(file));
  };

  const clearPersonImage = () => {
    if (personPreviewUrl) URL.revokeObjectURL(personPreviewUrl);
    setPersonImage(null);
    setPersonPreviewUrl('');
    if (selfieInputRef.current) selfieInputRef.current.value = '';
  };

  const runScreening = async ({ file = null, sample = null }) => {
    if (file && file.size > 10 * 1024 * 1024) {
      setErrorMsg('File exceeds the 10 MB upload limit.');
      return;
    }

    setErrorMsg('');
    setScreening(true);
    setScreeningSampleId(sample ? sample.id : null);
    setDossierTab('summary');
    setCopiedRaw(false);

    const formData = new FormData();
    if (file) {
      formData.append('file', file);
      setActiveCaseName(file.name);
      setCasePreviewUrl(URL.createObjectURL(file));
    } else if (sample) {
      formData.append('sample_id', sample.id);
      setActiveCaseName(sample.filename || sample.name || sample.id);
      setCasePreviewUrl(`/api/image/${encodeURIComponent(sample.filename || sample.id)}`);
    } else {
      setScreening(false);
      setScreeningSampleId(null);
      return;
    }

    if (docType && docType !== 'auto') {
      formData.append('document_type', docType);
    }
    if (personImage) {
      formData.append('person_image', personImage);
    }

    try {
      const res = await fetch('/api/screen', { method: 'POST', body: formData });
      const payload = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(payload.detail || `Screening failed (HTTP ${res.status})`);
      }
      setResult(payload);
    } catch (err) {
      setErrorMsg(err.message || 'Unable to screen document.');
      setResult(null);
    } finally {
      setScreening(false);
      setScreeningSampleId(null);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const dropped = e.dataTransfer?.files?.[0];
    if (dropped) runScreening({ file: dropped });
  };

  const resetCase = () => {
    setResult(null);
    setErrorMsg('');
    setActiveCaseName('');
    setCasePreviewUrl('');
    setCopiedRaw(false);
    if (docInputRef.current) docInputRef.current.value = '';
  };

  const exportMaskedDossier = () => {
    if (!result) return;
    const maskedSchema = {};
    for (const [k, info] of Object.entries(result.schema_fields || {})) {
      maskedSchema[k] = {
        value: maskIdentifier(k, info?.value),
        status: info?.status || 'unknown',
      };
    }
    const report = {
      document_name: activeCaseName || 'screened_document',
      document_type: result.document_type,
      verdict: result.verdict,
      authenticity_score: result.authenticity_score,
      risk_score: result.risk_score,
      quality_tier: result.quality_tier,
      ocr_extraction: result.ocr_extraction,
      schema_fields: maskedSchema,
      validation_rules: result.validation_rules || [],
      why_this_verdict: result.why_this_verdict || {},
      disclaimer:
        'Structural & forensic screening only; does not verify against official government registries.',
    };
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${(activeCaseName || 'document').replace(/\.[^.]+$/, '')}_dossier.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const openBatchBenchmark = async (forceRerun = false) => {
    setBenchmarkMode('batch');
    if (batchData && !forceRerun) return;
    setBenchmarkLoading(true);
    try {
      const url = forceRerun ? '/api/benchmark/batch?rerun=true' : '/api/benchmark/batch';
      const res = await fetch(url);
      if (res.ok) setBatchData(await res.json());
    } finally {
      setBenchmarkLoading(false);
    }
  };

  const openStandardBenchmark = async () => {
    setBenchmarkMode('standard');
    setBenchmarkLoading(true);
    try {
      const res = await fetch('/api/benchmark?real_ocr=true');
      if (res.ok) setStandardData(await res.json());
    } finally {
      setBenchmarkLoading(false);
    }
  };

  const filteredSamples = useMemo(() => {
    const q = sampleQuery.trim().toLowerCase();
    return samples.filter((s) => {
      if (sampleFilter === 'genuine' && s.label !== 'GENUINE') return false;
      if (sampleFilter === 'tampered' && s.label !== 'TAMPERED') return false;
      if (!q) return true;
      const hay = `${s.filename || ''} ${s.doc_type || ''} ${s.name || ''}`.toLowerCase();
      return hay.includes(q);
    });
  }, [samples, sampleFilter, sampleQuery]);

  const genuineCount = useMemo(
    () => samples.filter((s) => s.label === 'GENUINE').length,
    [samples]
  );
  const tamperedCount = useMemo(
    () => samples.filter((s) => s.label === 'TAMPERED').length,
    [samples]
  );

  const verdictMeta = getVerdictMeta(result?.verdict);
  const detectedId = extractDetectedId(result?.schema_fields);
  const ocrConfidence = result?.ocr_extraction?.confidence ?? 0;
  const ocrEngine = result?.ocr_extraction?.engine || result?.ocr_engine_used || 'unavailable';

  const why = result?.why_this_verdict || {};
  const detectorExplanations = why.detector_explanations || {};
  const schemaEntries = Object.entries(result?.schema_fields || {}).filter(
    ([key]) => key.toLowerCase() !== 'mrz'
  );
  const mrzEntry = Object.entries(result?.schema_fields || {}).find(
    ([key]) => key.toLowerCase() === 'mrz'
  );
  const validationRules = Array.isArray(result?.validation_rules) ? result.validation_rules : [];
  const rawOcrText = result?.signals?.nlp_validation?.extracted_full_text || '';
  const face = result?.face_verification;
  const qr = result?.qr_analysis;

  const isOnline = healthStatus === 'online';
  const isChecking = healthStatus === 'checking';

  return (
    <div className="page-shell">
      <header className="topbar">
        <div className="topbar-brand">
          <span className="brand-mark">DS</span>
          <span className="brand-name">DocuShield</span>
          <span className="brand-tag">SIH26188</span>
        </div>

        <div className="topbar-actions">
          <span
            className="status-pill"
            title={
              isOnline
                ? `OCR: ${health?.ocr?.primary_engine || 'ready'}`
                : isChecking
                  ? 'Connecting to backend...'
                  : 'Backend unreachable — ensure FastAPI server is running on port 8000'
            }
          >
            <span className={`dot ${isOnline ? 'online' : 'offline'}`} />
            {isOnline
              ? `API Ready (${health?.ocr?.primary_engine || 'OCR'})`
              : isChecking
                ? 'Connecting...'
                : 'API Offline'}
          </span>

          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => openBatchBenchmark(false)}
          >
            <Layers size={14} />
            Batch
          </button>

          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => {
              setBenchmarkMode('standard');
              if (!standardData) openStandardBenchmark();
            }}
          >
            <BarChart3 size={14} />
            Benchmark
          </button>
        </div>
      </header>

      {errorMsg && (
        <div className="error-strip" role="alert">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <AlertCircle size={15} />
            {errorMsg}
          </span>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => setErrorMsg('')}
            aria-label="Dismiss error"
          >
            <X size={14} />
          </button>
        </div>
      )}

      <main className="main-wrap">
        {!result ? (
          <>
            <section className="sheet">
              <div className="sheet-head">
                <span className="sheet-title">Document Intake</span>
                <span className="sheet-meta mono">
                  JPEG / PNG / WEBP · Max 10 MB · Offline Screening
                </span>
              </div>

              <div className="intake-grid">
                <div
                  className={`dropzone${isDragging ? ' dragging' : ''}`}
                  role="button"
                  tabIndex={0}
                  onClick={() => !screening && docInputRef.current?.click()}
                  onKeyDown={(e) => {
                    if ((e.key === 'Enter' || e.key === ' ') && !screening) {
                      e.preventDefault();
                      docInputRef.current?.click();
                    }
                  }}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={handleDrop}
                >
                  <div className="dropzone-icon">
                    {screening ? <Loader2 size={22} className="spin" /> : <Upload size={22} />}
                  </div>
                  <div style={{ fontWeight: 600, fontSize: 15 }}>
                    {screening
                      ? `Screening ${activeCaseName || 'document'}...`
                      : 'Drop identity document or click to upload'}
                  </div>
                  <div style={{ color: 'var(--ink-muted)', fontSize: 13, marginTop: 4 }}>
                    Runs ELA, copy-move, typography, OCR schema rules, and optional face match.
                  </div>
                  <div style={{ marginTop: 14 }}>
                    <span className="btn btn-sm">Choose File</span>
                  </div>
                  <input
                    ref={docInputRef}
                    type="file"
                    accept="image/jpeg,image/png,image/webp,image/bmp,image/tiff"
                    hidden
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file) runScreening({ file });
                    }}
                  />
                </div>

                <div className="intake-config">
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                    <div>
                      <label className="field-label" htmlFor="doc-type-select">
                        Document Category
                      </label>
                      <select
                        id="doc-type-select"
                        className="select-input"
                        value={docType}
                        onChange={(e) => setDocType(e.target.value)}
                        disabled={screening}
                      >
                        {DOC_TYPES.map((t) => (
                          <option key={t.value} value={t.value}>
                            {t.label}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div>
                      <span className="field-label">Optional Holder Selfie (Face Match)</span>
                      <div className="selfie-row">
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => selfieInputRef.current?.click()}
                          disabled={screening}
                        >
                          {personImage ? 'Replace Selfie' : 'Attach Selfie'}
                        </button>
                        {personImage && (
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            onClick={clearPersonImage}
                            disabled={screening}
                          >
                            Remove
                          </button>
                        )}
                        <input
                          ref={selfieInputRef}
                          type="file"
                          accept="image/jpeg,image/png,image/webp"
                          hidden
                          onChange={(e) => handlePersonImageSelect(e.target.files?.[0])}
                        />
                      </div>
                      {personPreviewUrl ? (
                        <div className="selfie-preview">
                          <img src={personPreviewUrl} alt="Holder selfie" />
                          <span className="mono" style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {personImage?.name || 'Selfie attached'}
                          </span>
                        </div>
                      ) : null}
                    </div>
                  </div>

                  <div className="intake-specs">
                    <div className="intake-spec-item">
                      <span className="intake-spec-key">Forensics</span>
                      <span>ELA · ORB Clone · Noise</span>
                    </div>
                    <div className="intake-spec-item">
                      <span className="intake-spec-key">OCR &amp; Layout</span>
                      <span>EasyOCR · YOLO Regions</span>
                    </div>
                    <div className="intake-spec-item">
                      <span className="intake-spec-key">Validation</span>
                      <span>Verhoeff · Regex · MRZ</span>
                    </div>
                    <div className="intake-spec-item">
                      <span className="intake-spec-key">Privacy</span>
                      <span>Offline · PII Masked</span>
                    </div>
                  </div>
                </div>
              </div>
            </section>

            <section className="sheet">
              <div className="sheet-head" style={{ flexWrap: 'wrap' }}>
                <span className="sheet-title">
                  Synthetic Dataset Specimens ({filteredSamples.length}/{samples.length})
                </span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <input
                    type="search"
                    className="search-input"
                    placeholder="Filter filename, name, type..."
                    value={sampleQuery}
                    onChange={(e) => setSampleQuery(e.target.value)}
                    aria-label="Filter specimens"
                  />
                  <div className="filter-tabs">
                    <button
                      type="button"
                      className={`filter-tab${sampleFilter === 'all' ? ' active' : ''}`}
                      onClick={() => setSampleFilter('all')}
                    >
                      All ({samples.length})
                    </button>
                    <button
                      type="button"
                      className={`filter-tab${sampleFilter === 'genuine' ? ' active' : ''}`}
                      onClick={() => setSampleFilter('genuine')}
                    >
                      Genuine ({genuineCount})
                    </button>
                    <button
                      type="button"
                      className={`filter-tab${sampleFilter === 'tampered' ? ' active' : ''}`}
                      onClick={() => setSampleFilter('tampered')}
                    >
                      Tampered ({tamperedCount})
                    </button>
                  </div>
                </div>
              </div>

              <div className="sample-grid">
                {filteredSamples.map((sample) => {
                  const isThisLoading = screening && screeningSampleId === sample.id;
                  return (
                    <button
                      key={sample.id}
                      type="button"
                      className={`sample-tile${isThisLoading ? ' screening-active' : ''}`}
                      disabled={screening}
                      onClick={() => runScreening({ sample })}
                    >
                      <div className="sample-thumb">
                        <img
                          src={
                            sample.thumbnail_b64 ||
                            `/api/image/${encodeURIComponent(sample.filename || sample.id)}`
                          }
                          alt={sample.filename}
                          loading="lazy"
                        />
                        {isThisLoading && (
                          <div className="sample-loading-badge">
                            <Loader2 size={13} className="spin" />
                            Screening...
                          </div>
                        )}
                      </div>
                      <div className="sample-meta-row">
                        <span className="sample-file mono">{sample.filename}</span>
                        <span
                          className={`tag ${
                            sample.label === 'GENUINE' ? 'tag-pass' : 'tag-fail'
                          }`}
                        >
                          {sample.label}
                        </span>
                      </div>
                      <div className="sample-holder">
                        {sample.name || 'Unnamed specimen'}
                      </div>
                      <div className="sample-footer">
                        <span className="mono">{sample.doc_type || 'Unknown'}</span>
                        <span>Inspect →</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </section>
          </>
        ) : (
          <>
            <div className="sheet case-bar">
              <div className="case-bar-left">
                <FileText size={16} />
                <span className="mono" style={{ fontWeight: 600 }}>
                  {activeCaseName || 'Screened Document'}
                </span>
                <span className="tag tag-info">{result.document_type || 'Unknown Type'}</span>
                {detectedId && <span className="chip mono">ID: {detectedId}</span>}
                <span className="chip mono tnum">
                  OCR: {ocrEngine} ({Math.round(ocrConfidence * 100)}%)
                </span>
              </div>

              <div className="case-bar-right">
                <button type="button" className="btn btn-sm" onClick={exportMaskedDossier}>
                  <Download size={13} />
                  Export JSON
                </button>
                <button type="button" className="btn btn-primary btn-sm" onClick={resetCase}>
                  <RotateCcw size={14} />
                  New Document
                </button>
              </div>
            </div>

            <div className="workbench-grid">
              <DocumentInspector result={result} previewUrl={casePreviewUrl} />

              <section className="sheet">
                <div className={`verdict-card ${verdictMeta.tone}`}>
                  <div className="verdict-head">
                    <div className="verdict-label">{verdictMeta.label}</div>
                    {why.human_review_required && (
                      <span className="tag tag-warning">Review Advised</span>
                    )}
                  </div>
                  <div className="verdict-desc">
                    {result.summary_explanation || verdictMeta.desc}
                  </div>
                </div>

                <div className="metrics-strip">
                  <div className="metric-cell">
                    <div className="metric-val tnum">
                      {Math.round(result.authenticity_score ?? 0)}
                      <span style={{ fontSize: 13, color: 'var(--ink-muted)' }}>/100</span>
                    </div>
                    <div className="metric-key">Authenticity</div>
                    <div className="score-bar-track">
                      <div
                        className="score-bar-fill"
                        style={{
                          width: `${Math.min(100, Math.max(0, result.authenticity_score ?? 0))}%`,
                          backgroundColor:
                            (result.authenticity_score ?? 0) >= 70
                              ? 'var(--ok-ink)'
                              : (result.authenticity_score ?? 0) >= 45
                                ? 'var(--warn-ink)'
                                : 'var(--bad-ink)',
                        }}
                      />
                    </div>
                  </div>
                  <div className="metric-cell">
                    <div className="metric-val tnum">
                      {Math.round(result.risk_score ?? 0)}
                      <span style={{ fontSize: 13, color: 'var(--ink-muted)' }}>/100</span>
                    </div>
                    <div className="metric-key">Risk Score</div>
                    <div className="score-bar-track">
                      <div
                        className="score-bar-fill"
                        style={{
                          width: `${Math.min(100, Math.max(0, result.risk_score ?? 0))}%`,
                          backgroundColor:
                            (result.risk_score ?? 0) <= 30
                              ? 'var(--ok-ink)'
                              : (result.risk_score ?? 0) <= 60
                                ? 'var(--warn-ink)'
                                : 'var(--bad-ink)',
                        }}
                      />
                    </div>
                  </div>
                  <div className="metric-cell">
                    <div className="metric-val mono">
                      {result.quality_tier ||
                        (typeof result.reliability_score === 'number'
                          ? `${Math.round(result.reliability_score * 100)}%`
                          : 'Standard')}
                    </div>
                    <div className="metric-key">Capture Quality</div>
                  </div>
                </div>

                <div className="disclaimer-line">
                  <ShieldAlert size={13} />
                  <span>
                    Structural &amp; forensic screening only — does not query UIDAI, PAN, or
                    government databases.
                  </span>
                </div>

                <div className="seg-tabs" role="tablist" aria-label="Dossier sections">
                  <button
                    type="button"
                    className={`seg-tab${dossierTab === 'summary' ? ' active' : ''}`}
                    onClick={() => setDossierTab('summary')}
                  >
                    Summary &amp; Signals
                  </button>
                  <button
                    type="button"
                    className={`seg-tab${dossierTab === 'fields' ? ' active' : ''}`}
                    onClick={() => setDossierTab('fields')}
                  >
                    Extracted Fields ({schemaEntries.length})
                  </button>
                  <button
                    type="button"
                    className={`seg-tab${dossierTab === 'raw' ? ' active' : ''}`}
                    onClick={() => setDossierTab('raw')}
                  >
                    Raw OCR
                  </button>
                </div>

                <div className="dossier-body">
                  {dossierTab === 'summary' && (
                    <>
                      {((why.critical_evidence && why.critical_evidence.length > 0) ||
                        (why.detected_anomalies && why.detected_anomalies.length > 0) ||
                        (why.cautions && why.cautions.length > 0) ||
                        (why.positive_checks && why.positive_checks.length > 0)) && (
                        <div className="signal-group">
                          {(why.critical_evidence || []).map((item, idx) => (
                            <div key={`crit-${idx}`} className="signal-row crit">
                              <AlertCircle size={14} style={{ flexShrink: 0, marginTop: 2 }} />
                              <span>{item}</span>
                            </div>
                          ))}
                          {(why.detected_anomalies || []).map((item, idx) => (
                            <div key={`anom-${idx}`} className="signal-row crit">
                              <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: 2 }} />
                              <span>{item}</span>
                            </div>
                          ))}
                          {(why.cautions || []).map((item, idx) => (
                            <div key={`warn-${idx}`} className="signal-row warn">
                              <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: 2 }} />
                              <span>{item}</span>
                            </div>
                          ))}
                          {(why.positive_checks || []).map((item, idx) => (
                            <div key={`ok-${idx}`} className="signal-row ok">
                              <Check size={14} style={{ flexShrink: 0, marginTop: 2 }} />
                              <span>{item}</span>
                            </div>
                          ))}
                        </div>
                      )}

                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Detector Layer</th>
                            <th>Signal</th>
                            <th>Assessment</th>
                          </tr>
                        </thead>
                        <tbody>
                          {DETECTOR_LABELS.map(({ key, label }) => {
                            const layer = detectorExplanations[key] || {};
                            const status = layer.status || 'UNKNOWN';
                            return (
                              <tr key={key}>
                                <td style={{ fontWeight: 500, whiteSpace: 'nowrap' }}>{label}</td>
                                <td style={{ whiteSpace: 'nowrap' }}>
                                  <span className={`tag ${tagClassForStatus(status)}`}>
                                    {status}
                                  </span>
                                </td>
                                <td style={{ color: 'var(--ink-secondary)' }}>
                                  {layer.explanation || 'No anomalies reported.'}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>

                      {face && face.status && face.status !== 'NOT_PERFORMED' && (
                        <div className="face-strip">
                          {face.document_face_b64 && (
                            <img
                              className="face-thumb"
                              src={face.document_face_b64}
                              alt="Document portrait"
                            />
                          )}
                          {face.person_face_b64 && (
                            <img
                              className="face-thumb"
                              src={face.person_face_b64}
                              alt="Selfie portrait"
                            />
                          )}
                          <div style={{ flex: 1 }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
                              <span style={{ fontWeight: 600 }}>Biometric Face Match</span>
                              <span className={`tag ${tagClassForStatus(face.status)}`}>
                                {face.status}
                              </span>
                              {typeof face.similarity === 'number' && (
                                <span className="mono tnum" style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
                                  {Math.round(face.similarity * 100)}%
                                </span>
                              )}
                            </div>
                            <div style={{ fontSize: 13, color: 'var(--ink-secondary)' }}>
                              {face.explanation}
                            </div>
                          </div>
                        </div>
                      )}
                    </>
                  )}

                  {dossierTab === 'fields' && (
                    <>
                      {qr && qr.status && qr.status !== 'NOT_PRESENT' && (
                        <div className="signal-group">
                          <div className="signal-row warn">
                            <span className={`tag ${tagClassForStatus(qr.status)}`}>
                              QR: {qr.status}
                            </span>
                            <span>{qr.disclaimer || 'QR payload inspected locally.'}</span>
                          </div>
                        </div>
                      )}

                      {schemaEntries.length > 0 ? (
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Field</th>
                              <th>Extracted Value</th>
                              <th>Status</th>
                            </tr>
                          </thead>
                          <tbody>
                            {schemaEntries.map(([key, info]) => (
                              <tr key={key}>
                                <td style={{ fontWeight: 500, whiteSpace: 'nowrap' }}>
                                  {formatFieldLabel(key)}
                                </td>
                                <td className="mono">
                                  {maskIdentifier(key, info?.value)}
                                </td>
                                <td style={{ whiteSpace: 'nowrap' }}>
                                  <span className={`tag ${tagClassForStatus(info?.status)}`}>
                                    {info?.status || 'unknown'}
                                  </span>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      ) : (
                        <div style={{ color: 'var(--ink-muted)', fontSize: 13 }}>
                          No structured schema fields extracted.
                        </div>
                      )}

                      {mrzEntry && !isPlaceholderValue(mrzEntry[1]?.value) && (
                        <div>
                          <div className="field-label" style={{ marginTop: 14 }}>
                            Machine Readable Zone (MRZ)
                          </div>
                          <pre className="mrz-pre">{String(mrzEntry[1].value)}</pre>
                        </div>
                      )}

                      {validationRules.length > 0 && (
                        <div style={{ marginTop: 14 }}>
                          <div className="field-label">Schema &amp; Consistency Rules</div>
                          <table className="data-table">
                            <thead>
                              <tr>
                                <th>Rule</th>
                                <th>Outcome</th>
                                <th>Details</th>
                              </tr>
                            </thead>
                            <tbody>
                              {validationRules.map((rule, idx) => (
                                <tr key={`${rule.rule || 'rule'}-${idx}`}>
                                  <td style={{ fontWeight: 500 }}>{rule.rule}</td>
                                  <td style={{ whiteSpace: 'nowrap' }}>
                                    <span className={`tag ${tagClassForStatus(rule.status)}`}>
                                      {rule.status}
                                    </span>
                                  </td>
                                  <td style={{ color: 'var(--ink-secondary)' }}>{rule.details}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </>
                  )}

                  {dossierTab === 'raw' && (
                    <>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <span className="sheet-meta mono">
                          {rawOcrText ? `${rawOcrText.length} chars` : 'Empty output'}
                        </span>
                        {rawOcrText && (
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => {
                              navigator.clipboard?.writeText(rawOcrText);
                              setCopiedRaw(true);
                              setTimeout(() => setCopiedRaw(false), 1800);
                            }}
                          >
                            {copiedRaw ? <Check size={13} /> : <Copy size={13} />}
                            {copiedRaw ? 'Copied' : 'Copy text'}
                          </button>
                        )}
                      </div>
                      <pre className="raw-pre">
                        {rawOcrText || 'No raw OCR text captured for this image.'}
                      </pre>
                    </>
                  )}
                </div>
              </section>
            </div>
          </>
        )}
      </main>

      <footer className="footer">
        <span>DocuShield · Offline Identity Document Forensics (SIH26188)</span>
        <span className="mono">
          Non-authoritative screening aid · Human verification required
        </span>
      </footer>

      {benchmarkMode && (
        <BenchmarkModal
          mode={benchmarkMode}
          setMode={setBenchmarkMode}
          loading={benchmarkLoading}
          batchData={batchData}
          standardData={standardData}
          onRunBatch={openBatchBenchmark}
          onRunStandard={openStandardBenchmark}
          onClose={() => setBenchmarkMode(null)}
        />
      )}
    </div>
  );
}
