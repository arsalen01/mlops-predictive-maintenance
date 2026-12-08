'use client';

import { useCallback, useEffect, useState } from 'react';
import Link from 'next/link';
import { getMetricsSummary } from '@/services/api';

interface LiveMetrics {
  failure_rate: number;
  predictions_failure: number;
  predictions_normal: number;
  decision_threshold: number;
  model_loaded: number;
  drift_score: number;
  drift_detected: number;
  prediction_latency_p95: number;
}

export default function LivePage() {
  const [metrics, setMetrics] = useState<LiveMetrics | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null);

  const refresh = useCallback(async () => {
    try {
      setMetrics(await getMetricsSummary() as LiveMetrics);
      setError(null);
      setUpdatedAt(new Date());
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Monitoring API unavailable');
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 15000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const total = (metrics?.predictions_failure ?? 0) + (metrics?.predictions_normal ?? 0);

  return (
    <div style={{ maxWidth: 1000, margin: '0 auto' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 16, marginBottom: 28 }}>
        <div>
          <h1 className="section-title">Operations Monitor</h1>
          <p className="section-subtitle">Live inference, failure-risk, model readiness, and drift metrics.</p>
        </div>
        <div style={{ textAlign: 'right', fontSize: 12, color: 'var(--text-3)' }}>
          {updatedAt ? `Updated ${updatedAt.toLocaleTimeString()}` : 'Connecting…'}
          <div><button className="btn-secondary" onClick={() => void refresh()}>Refresh</button></div>
        </div>
      </div>

      {error && <div className="alert alert-error" role="alert">{error}</div>}
      {!metrics && !error && <div className="card" style={{ padding: 32 }}>Loading operations metrics…</div>}

      {metrics && (
        <>
          <div className="card" style={{ padding: 20, marginBottom: 20 }}>
            <strong>Model status: </strong>
            <span className={`badge ${metrics.model_loaded ? 'badge-safe' : 'badge-failure'}`}>
              {metrics.model_loaded ? 'CHAMPION READY' : 'MODEL UNAVAILABLE'}
            </span>
            <span style={{ marginLeft: 16, color: 'var(--text-3)' }}>
              Drift {metrics.drift_detected ? 'detected' : 'stable'} · {(metrics.drift_score * 100).toFixed(1)}%
            </span>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: 16 }}>
            <div className="stat-block"><div className="stat-value">{total.toLocaleString()}</div><div className="stat-label">Predictions served</div></div>
            <div className="stat-block"><div className="stat-value" style={{ color: 'var(--failure)' }}>{metrics.predictions_failure.toLocaleString()}</div><div className="stat-label">High-risk predictions</div></div>
            <div className="stat-block"><div className="stat-value">{(metrics.failure_rate * 100).toFixed(1)}%</div><div className="stat-label">Predicted failure rate</div></div>
            <div className="stat-block"><div className="stat-value">{(metrics.decision_threshold * 100).toFixed(0)}%</div><div className="stat-label">Decision threshold</div></div>
            <div className="stat-block"><div className="stat-value">{metrics.prediction_latency_p95 ? `${(metrics.prediction_latency_p95 * 1000).toFixed(0)} ms` : '—'}</div><div className="stat-label">Prediction latency p95</div></div>
          </div>
        </>
      )}

      <div style={{ display: 'flex', gap: 12, marginTop: 24 }}>
        <Link href="/predict" className="btn-primary" style={{ textDecoration: 'none' }}>Assess sensor readings</Link>
        <Link href="/monitoring" className="btn-secondary" style={{ textDecoration: 'none' }}>Full monitoring</Link>
      </div>
    </div>
  );
}
