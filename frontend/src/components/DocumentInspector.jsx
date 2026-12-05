import React, { useEffect, useMemo, useState } from 'react';
import { Maximize2, Minimize2 } from 'lucide-react';

const VIEW_TABS = [
  { id: 'annotated', label: 'Annotated' },
  { id: 'fields', label: 'Fields' },
  { id: 'original', label: 'Original' },
  { id: 'ela', label: 'ELA' },
  { id: 'edges', label: 'Edges' },
  { id: 'copymove', label: 'Copy-Move' },
];

function toPercentRect(box, imgWidth, imgHeight) {
  if (!Array.isArray(box) || box.length < 4) return null;
  const [rawX, rawY, rawW, rawH] = box.map(Number);
  if ([rawX, rawY, rawW, rawH].some((n) => Number.isNaN(n))) return null;

  const isNormalized = rawX <= 1 && rawY <= 1 && rawW <= 1 && rawH <= 1;
  if (isNormalized) {
    return {
      left: `${Math.max(0, rawX * 100)}%`,
      top: `${Math.max(0, rawY * 100)}%`,
      width: `${Math.min(100, Math.max(0, rawW * 100))}%`,
      height: `${Math.min(100, Math.max(0, rawH * 100))}%`,
    };
  }

  if (!imgWidth || !imgHeight) return null;
  return {
    left: `${Math.max(0, (rawX / imgWidth) * 100)}%`,
    top: `${Math.max(0, (rawY / imgHeight) * 100)}%`,
    width: `${Math.min(100, Math.max(0, (rawW / imgWidth) * 100))}%`,
    height: `${Math.min(100, Math.max(0, (rawH / imgHeight) * 100))}%`,
  };
}

export default function DocumentInspector({ result, previewUrl }) {
  const [view, setView] = useState('annotated');
  const [zoomed, setZoomed] = useState(false);
  const [activeRegion, setActiveRegion] = useState(null);

  useEffect(() => {
    setActiveRegion(null);
    setZoomed(false);
  }, [result]);

  useEffect(() => {
    setActiveRegion(null);
  }, [view]);

  const dims = result?.image_dimensions || {};
  const visualizations = result?.visualizations || {};
  const flaggedRegions = Array.isArray(result?.flagged_regions) ? result.flagged_regions : [];
  const detectedFields = Array.isArray(result?.detected_fields) ? result.detected_fields : [];

  const originalSrc = result?.original_image_data_uri || previewUrl || '';

  const activeImageSrc = useMemo(() => {
    switch (view) {
      case 'ela':
        return visualizations.ela_heatmap || originalSrc;
      case 'edges':
        return visualizations.edge_gradient_map || originalSrc;
      case 'copymove':
        return visualizations.copy_move_matches || originalSrc;
      default:
        return originalSrc;
    }
  }, [view, visualizations, originalSrc]);

  const activeCaption = useMemo(() => {
    switch (view) {
      case 'annotated':
        return flaggedRegions.length
          ? `${flaggedRegions.length} anomalous region${flaggedRegions.length === 1 ? '' : 's'} localized`
          : 'No localized tamper regions flagged';
      case 'fields':
        return `${detectedFields.length} document region${detectedFields.length === 1 ? '' : 's'} detected`;
      case 'ela':
        return 'Error Level Analysis (JPEG recompression residual)';
      case 'edges':
        return 'Sobel edge & luminance gradient map';
      case 'copymove':
        return 'ORB keypoint self-similarity / clone match map';
      default:
        return 'Unmodified input raster';
    }
  }, [view, flaggedRegions.length, detectedFields.length]);

  return (
    <section className="sheet">
      <div className="sheet-head">
        <span className="sheet-title">Visual Light Table</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          {dims.width && dims.height ? (
            <span className="sheet-meta mono tnum">
              {dims.width}×{dims.height}px
            </span>
          ) : null}
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => setZoomed((prev) => !prev)}
            title={zoomed ? 'Fit image to frame' : 'Inspect at 1:1 native scale'}
          >
            {zoomed ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
            {zoomed ? 'Fit' : '1:1'}
          </button>
        </div>
      </div>

      <div className="seg-tabs" role="tablist" aria-label="Inspector view">
        {VIEW_TABS.map((tab) => {
          const label =
            tab.id === 'fields'
              ? `${tab.label} (${detectedFields.length})`
              : tab.id === 'annotated' && flaggedRegions.length > 0
                ? `${tab.label} (${flaggedRegions.length})`
                : tab.label;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={view === tab.id}
              className={`seg-tab${view === tab.id ? ' active' : ''}`}
              onClick={() => setView(tab.id)}
            >
              {label}
            </button>
          );
        })}
      </div>

      <div className={`lighttable${zoomed ? ' zoomed' : ''}`}>
        {activeImageSrc ? (
          <div className={`canvas-frame${zoomed ? ' zoomed' : ''}`}>
            <img src={activeImageSrc} alt={`${view} forensic view`} />

            {view === 'annotated' &&
              flaggedRegions.map((region, idx) => {
                const rect = toPercentRect(region.box, dims.width, dims.height);
                if (!rect) return null;
                const color = region.color || '#B91C1C';
                const isSelected = activeRegion?.idx === idx && activeRegion?.kind === 'flag';
                return (
                  <div
                    key={`${region.layer || 'region'}-${idx}`}
                    title={region.reason || region.label || ''}
                    onMouseEnter={() => setActiveRegion({ kind: 'flag', idx, data: region })}
                    onClick={() =>
                      setActiveRegion((prev) =>
                        prev?.idx === idx && prev?.kind === 'flag'
                          ? null
                          : { kind: 'flag', idx, data: region }
                      )
                    }
                    style={{
                      position: 'absolute',
                      ...rect,
                      border: `${isSelected ? 2.5 : 2}px solid ${color}`,
                      backgroundColor: isSelected ? `${color}28` : `${color}14`,
                      cursor: 'pointer',
                    }}
                  >
                    <span className="overlay-tag" style={{ backgroundColor: color }}>
                      {region.label || region.layer || 'Flag'}
                    </span>
                  </div>
                );
              })}

            {view === 'fields' &&
              detectedFields.map((field, idx) => {
                const rect = toPercentRect(field.box, dims.width, dims.height);
                if (!rect) return null;
                const confPct =
                  typeof field.confidence === 'number'
                    ? ` ${Math.round(field.confidence * 100)}%`
                    : '';
                const isSelected = activeRegion?.idx === idx && activeRegion?.kind === 'field';
                return (
                  <div
                    key={`${field.label || 'field'}-${idx}`}
                    title={field.source ? `Source: ${field.source}` : field.label}
                    onMouseEnter={() => setActiveRegion({ kind: 'field', idx, data: field })}
                    onClick={() =>
                      setActiveRegion((prev) =>
                        prev?.idx === idx && prev?.kind === 'field'
                          ? null
                          : { kind: 'field', idx, data: field }
                      )
                    }
                    style={{
                      position: 'absolute',
                      ...rect,
                      border: `${isSelected ? 2 : 1.5}px solid #1D3557`,
                      backgroundColor: isSelected
                        ? 'rgba(29, 53, 87, 0.16)'
                        : 'rgba(29, 53, 87, 0.07)',
                      cursor: 'pointer',
                    }}
                  >
                    <span className="overlay-tag" style={{ backgroundColor: '#1D3557' }}>
                      {field.label || 'Field'}
                      {confPct}
                    </span>
                  </div>
                );
              })}
          </div>
        ) : (
          <div className="mono" style={{ color: 'var(--ink-muted)', padding: '32px' }}>
            Preview unavailable
          </div>
        )}
      </div>

      {activeRegion && (
        <div
          className="region-detail"
          style={
            activeRegion.kind === 'field'
              ? { background: 'var(--info-bg)', color: 'var(--info-ink)' }
              : undefined
          }
        >
          <span>
            <strong className="mono">
              {activeRegion.data.label || activeRegion.data.layer || 'Region'}:
            </strong>{' '}
            {activeRegion.kind === 'flag'
              ? activeRegion.data.reason || 'Forensic anomaly localized inside bounding box.'
              : `Detected via ${activeRegion.data.source || 'layout detector'}${
                  typeof activeRegion.data.confidence === 'number'
                    ? ` (${Math.round(activeRegion.data.confidence * 100)}% confidence)`
                    : ''
                }.`}
          </span>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => setActiveRegion(null)}
          >
            Clear
          </button>
        </div>
      )}

      <div className="inspector-strip">
        <span className="chip">{activeCaption}</span>
        {result?.field_detection_model ? (
          <span className="chip mono">{result.field_detection_model}</span>
        ) : null}
        {view === 'annotated' && flaggedRegions.length > 0 ? (
          <span className="chip">Hover or click boxes to inspect region reason</span>
        ) : null}
      </div>
    </section>
  );
}
