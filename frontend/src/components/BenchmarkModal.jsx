import React from 'react';
import { RefreshCw, X } from 'lucide-react';

export default function BenchmarkModal({
  mode,
  setMode,
  loading,
  batchData,
  standardData,
  onRunBatch,
  onRunStandard,
  onClose,
}) {
  const data = mode === 'batch' ? batchData : standardData;
  const m = data?.metrics || {};
  const records = data?.all_records || data?.details || [];

  return (
    <div className="modal-backdrop" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal-box">
        <div className="sheet-head">
          <div className="sheet-title">
            {mode === 'batch' ? 'Batch Evaluation Report' : '20-Document Synthetic Benchmark'}
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <div className="filter-tabs">
              <button
                className={`filter-tab ${mode === 'batch' ? 'active' : ''}`}
                onClick={() => { setMode('batch'); if (!batchData) onRunBatch(false); }}
              >
                Batch Dataset
              </button>
              <button
                className={`filter-tab ${mode === 'standard' ? 'active' : ''}`}
                onClick={() => { setMode('standard'); if (!standardData) onRunStandard(); }}
              >
                Synthetic 20-Doc
              </button>
            </div>
            <button className="btn btn-sm btn-ghost" onClick={onClose} title="Close">
              <X size={15} />
            </button>
          </div>
        </div>

        <div className="modal-body">
          {loading ? (
            <div style={{ padding: '48px 0', textAlign: 'center', color: 'var(--ink-muted)' }}>
              <RefreshCw size={22} className="spin" style={{ marginBottom: 10 }} />
              <div style={{ fontSize: 13 }}>Running evaluation pipeline...</div>
            </div>
          ) : data ? (
            <>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
                <span className="sheet-meta">
                  {data.total_documents || records.length} documents evaluated
                  {data.elapsed_seconds ? ` in ${data.elapsed_seconds}s` : ''}
                </span>
                <button
                  className="btn btn-sm"
                  onClick={() => (mode === 'batch' ? onRunBatch(true) : onRunStandard())}
                >
                  <RefreshCw size={13} /> Re-run
                </button>
              </div>

              <div className="stat-row-4">
                <div>
                  <div className="metric-val">{m.accuracy ?? m.accuracy_pct ?? '—'}%</div>
                  <div className="metric-key">Accuracy</div>
                </div>
                <div>
                  <div className="metric-val">{m.precision ?? '—'}%</div>
                  <div className="metric-key">Precision</div>
                </div>
                <div>
                  <div className="metric-val">{m.recall ?? '—'}%</div>
                  <div className="metric-key">Recall</div>
                </div>
                <div>
                  <div className="metric-val">{m.f1_score ?? m.f1 ?? '—'}%</div>
                  <div className="metric-key">F1 Score</div>
                </div>
              </div>

              <div style={{ display: 'flex', gap: 16, fontSize: 12, color: 'var(--ink-secondary)' }} className="mono">
                <span>TP: <strong>{m.tp ?? m.true_positives ?? 0}</strong></span>
                <span>TN: <strong>{m.tn ?? m.true_negatives ?? 0}</strong></span>
                <span>FP: <strong>{m.fp ?? m.false_positives ?? 0}</strong></span>
                <span>FN: <strong>{m.fn ?? m.false_negatives ?? 0}</strong></span>
              </div>

              {records.length > 0 && (
                <div style={{ border: '1px solid var(--rule)', borderRadius: 4, maxHeight: 300, overflowY: 'auto' }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Document</th>
                        <th>Expected</th>
                        <th>Verdict</th>
                        <th>Score</th>
                        <th>Outcome</th>
                      </tr>
                    </thead>
                    <tbody>
                      {records.map((item, idx) => {
                        const statusText = item.classification_status || item.status_tag || item.status || '';
                        const ok = statusText.includes('CORRECT');
                        const verd = item.final_prediction || item.final_verdict || item.predicted_verdict;
                        return (
                          <tr key={idx}>
                            <td className="mono">{item.filename}</td>
                            <td>{item.ground_truth_label || item.expected_label || item.actual_label || '—'}</td>
                            <td className="mono">{verd}</td>
                            <td className="mono">{item.authenticity_score}%</td>
                            <td>
                              <span className={`tag ${ok ? 'tag-clean' : 'tag-strong'}`}>
                                {ok ? 'Pass' : 'Miss'}
                              </span>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          ) : (
            <div style={{ padding: '36px 0', textAlign: 'center', color: 'var(--ink-muted)' }}>
              Select a benchmark mode to view results.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
