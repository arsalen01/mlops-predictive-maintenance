'use client';

import { useRef, useState, DragEvent } from 'react';
import { predictBatch, BatchResponse } from '@/services/api';

export default function FileUploader() {
  const [file, setFile] = useState<File | null>(null);
  const [dragover, setDragover] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<BatchResponse | null>(null);
  const [preview, setPreview] = useState<string[][]>([]);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = (selected: File) => {
    if (!selected.name.toLowerCase().endsWith('.csv')) {
      setError('Please select a CSV file.');
      return;
    }
    setFile(selected);
    setError(null);
    setResult(null);
    const reader = new FileReader();
    reader.onload = event => {
      const text = String(event.target?.result ?? '');
      setPreview(text.trim().split(/\r?\n/).slice(0, 6).map(line => line.split(',')));
    };
    reader.readAsText(selected);
  };

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragover(false);
    const selected = event.dataTransfer.files[0];
    if (selected) handleFile(selected);
  };

  const handleProcess = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      setResult(await predictBatch(file));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Batch scoring failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 24, maxWidth: 1000, margin: '0 auto' }}>
      <div
        className={`drop-zone ${dragover ? 'dragover' : ''}`}
        onDrop={onDrop}
        onDragOver={event => { event.preventDefault(); setDragover(true); }}
        onDragLeave={() => setDragover(false)}
        onClick={() => inputRef.current?.click()}
      >
        <div className="drop-zone-icon">📡</div>
        <div style={{ fontSize: 15, fontWeight: 700, marginBottom: 6 }}>Drop machine sensor CSV here</div>
        <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>CSV with AI4I sensor feature columns</div>
        <input
          ref={inputRef}
          type="file"
          accept=".csv"
          style={{ display: 'none' }}
          onChange={event => { const selected = event.target.files?.[0]; if (selected) handleFile(selected); }}
        />
      </div>

      {file && (
        <div className="alert alert-info" style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <span style={{ flex: 1 }}><strong>{file.name}</strong> — {(file.size / 1024).toFixed(1)} KB</span>
          <button className="btn-secondary" onClick={() => { setFile(null); setPreview([]); setResult(null); }}>
            Remove
          </button>
        </div>
      )}

      {preview.length > 1 && (
        <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
          <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border)', fontWeight: 700 }}>
            CSV preview (first five rows)
          </div>
          <div style={{ overflowX: 'auto' }}>
            <table className="data-table">
              <thead><tr>{preview[0].map((heading, index) => <th key={index}>{heading}</th>)}</tr></thead>
              <tbody>
                {preview.slice(1).map((row, rowIndex) => (
                  <tr key={rowIndex}>{preview[0].map((_, columnIndex) => <td key={columnIndex}>{row[columnIndex]}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {file && (
        <button className="btn-primary" onClick={handleProcess} disabled={loading} style={{ alignSelf: 'flex-start' }}>
          {loading ? <span className="spinner" /> : null}
          {loading ? 'Scoring readings...' : 'Score sensor batch'}
        </button>
      )}
      {error && <div className="alert alert-error">⚠ {error}</div>}

      {result && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          <div className="alert alert-success">✓ Batch scoring complete</div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 16 }}>
            <div className="stat-block"><div className="stat-value">{result.total}</div><div className="stat-label">Machines scored</div></div>
            <div className="stat-block"><div className="stat-value" style={{ color: 'var(--failure)' }}>{result.failures_detected}</div><div className="stat-label">High-risk predictions</div></div>
            <div className="stat-block"><div className="stat-value">{result.total ? ((result.failures_detected / result.total) * 100).toFixed(1) : '0.0'}%</div><div className="stat-label">Predicted failure rate</div></div>
          </div>
          <a href={result.csv_url} download="maintenance_predictions.csv" className="btn-secondary" style={{ alignSelf: 'flex-start', textDecoration: 'none' }}>
            ⬇ Download scored sensor CSV
          </a>
          <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
            <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border)', fontWeight: 700 }}>
              Prediction results
            </div>
            <div style={{ overflowX: 'auto' }}>
              <table className="data-table">
                <thead><tr><th>Machine</th><th>Risk</th><th>Failure probability</th></tr></thead>
                <tbody>
                  {result.results.slice(0, 10).map(row => (
                    <tr key={row.index}>
                      <td>{row.index}</td>
                      <td className={row.predicted_failure ? 'failure-cell' : 'safe-cell'}>
                        <span className={`badge ${row.predicted_failure ? 'badge-failure' : 'badge-safe'}`}>
                          {row.predicted_failure ? 'HIGH RISK' : 'NORMAL'}
                        </span>
                      </td>
                      <td>{(row.failure_probability * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
