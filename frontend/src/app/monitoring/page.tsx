'use client';

import { useCallback, useEffect, useState } from 'react';
import { getMetricsSummary } from '@/services/api';

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
const GRAFANA_URL = process.env.NEXT_PUBLIC_GRAFANA_URL || 'http://localhost:3001';

interface DriftStatus {
  drift_detected: boolean;
  status: string;
  last_check: string | null;
  report_available: boolean;
  drift_score: number;
  drifted_features_count: number;
}

interface ModelMetadata {
  model_name: string;
  version: string;
  source: string;
  loaded_at: string;
  mlflow_run_id: string;
  algorithm: string;
  threshold: number;
  features: string[];
}

interface Metrics {
  failure_rate: number;
  predictions_failure: number;
  predictions_normal: number;
  prediction_latency_p50: number;
  prediction_latency_p95: number;
  prediction_latency_p99: number;
  prediction_errors: number;
  model_loaded: number;
  drift_score: number;
  drift_detected: number;
  drift_features_count: number;
  http_requests_total: number;
  k8s_running_pods: number;
  k8s_pending_pods: number;
  k8s_failed_pods: number;
  k8s_restart_pods: number;
  k8s_cpu_by_pod: Record<string, number>;
  k8s_mem_by_pod: Record<string, number>;
}

function Metric({ label, value, detail }: { label: string; value: string | number; detail?: string }) {
  return (
    <div className="card" style={{ padding: 20 }}>
      <div style={{ color: 'var(--text-3)', fontSize: 11, fontWeight: 700, textTransform: 'uppercase' }}>{label}</div>
      <div style={{ fontSize: 25, fontWeight: 800, marginTop: 8 }}>{value}</div>
      {detail && <div style={{ fontSize: 12, color: 'var(--text-3)', marginTop: 4 }}>{detail}</div>}
    </div>
  );
}

export default function MonitoringPage() {
  const [drift, setDrift] = useState<DriftStatus | null>(null);
  const [model, setModel] = useState<ModelMetadata | null>(null);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [driftResponse, modelResponse, metricsResponse] = await Promise.all([
        fetch(`${API_URL}/drift-status`),
        fetch(`${API_URL}/model-metadata`),
        getMetricsSummary(),
      ]);
      if (!driftResponse.ok || !modelResponse.ok) {
        throw new Error('Backend monitoring endpoints are unavailable');
      }
      setDrift(await driftResponse.json() as DriftStatus);
      setModel(await modelResponse.json() as ModelMetadata);
      setMetrics(metricsResponse as Metrics);
      setError(null);
      setUpdatedAt(new Date());
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Monitoring data unavailable');
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 30000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const total = (metrics?.predictions_failure ?? 0) + (metrics?.predictions_normal ?? 0);
  const pods = Object.keys(metrics?.k8s_cpu_by_pod ?? {});

  return (
    <div style={{ maxWidth: 1200, margin: '0 auto' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 16, marginBottom: 24 }}>
        <div>
          <h1 className="section-title">Predictive Maintenance Monitoring</h1>
          <p className="section-subtitle">Champion model, sensor drift, API health, and Kubernetes capacity.</p>
        </div>
        <div style={{ textAlign: 'right' }}>
          {updatedAt && <div style={{ color: 'var(--text-3)', fontSize: 12 }}>Updated {updatedAt.toLocaleTimeString()}</div>}
          <button className="btn-secondary" onClick={() => void refresh()}>Refresh</button>
          <a href={GRAFANA_URL} target="_blank" rel="noreferrer" className="btn-primary" style={{ textDecoration: 'none', marginLeft: 8 }}>Grafana</a>
        </div>
      </div>

      {error && <div className="alert alert-error" role="alert">{error}</div>}
      {drift && (
        <div className={`alert ${drift.drift_detected ? 'alert-error' : 'alert-success'}`} style={{ marginBottom: 20 }}>
          <strong>{drift.drift_detected ? 'Sensor drift detected' : 'Sensor distributions stable'}</strong>
          <span style={{ marginLeft: 12 }}>
            {drift.drifted_features_count} drifted features · {(drift.drift_score * 100).toFixed(1)}% drift share
          </span>
          {drift.last_check && <span style={{ marginLeft: 12 }}>Checked {new Date(drift.last_check).toLocaleString()}</span>}
        </div>
      )}

      <h2 className="section-title" style={{ fontSize: 17, margin: '24px 0 12px' }}>Inference and model</h2>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: 14 }}>
        <Metric label="Model readiness" value={metrics?.model_loaded ? 'Ready' : 'Unavailable'} detail={model?.model_name} />
        <Metric label="Model version" value={model?.version ?? '—'} detail={model?.algorithm} />
        <Metric label="Scored machines" value={total.toLocaleString()} />
        <Metric label="High-risk predictions" value={(metrics?.predictions_failure ?? 0).toLocaleString()} detail={`${((metrics?.failure_rate ?? 0) * 100).toFixed(1)}% current rate`} />
        <Metric label="Decision threshold" value={`${((model?.threshold ?? 0) * 100).toFixed(1)}%`} detail="Failure probability" />
        <Metric label="Model inputs" value={model?.features.length ?? 0} detail="AI4I sensor features" />
      </div>

      <h2 className="section-title" style={{ fontSize: 17, margin: '24px 0 12px' }}>Service and cluster</h2>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: 14 }}>
        <Metric label="API errors" value={metrics?.prediction_errors ?? 0} />
        <Metric label="Latency p95" value={`${((metrics?.prediction_latency_p95 ?? 0) * 1000).toFixed(0)} ms`} />
        <Metric label="Running pods" value={metrics?.k8s_running_pods ?? 0} detail="predictive-maintenance namespace" />
        <Metric label="Pending / failed pods" value={`${metrics?.k8s_pending_pods ?? 0} / ${metrics?.k8s_failed_pods ?? 0}`} />
        <Metric label="Pod restarts" value={metrics?.k8s_restart_pods ?? 0} />
        <Metric label="HTTP requests" value={metrics?.http_requests_total ?? 0} />
      </div>

      <h2 className="section-title" style={{ fontSize: 17, margin: '24px 0 12px' }}>Pod resources</h2>
      <div className="card" style={{ padding: 20 }}>
        {pods.length === 0 ? <span style={{ color: 'var(--text-3)' }}>No pod resource metrics available.</span> : (
          <div style={{ overflowX: 'auto' }}>
            <table className="data-table">
              <thead><tr><th>Pod</th><th>CPU (cores)</th><th>Memory</th></tr></thead>
              <tbody>{pods.map(pod => (
                <tr key={pod}>
                  <td>{pod}</td>
                  <td>{(metrics?.k8s_cpu_by_pod[pod] ?? 0).toFixed(3)}</td>
                  <td>{((metrics?.k8s_mem_by_pod[pod] ?? 0) / (1024 * 1024)).toFixed(1)} MiB</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        )}
      </div>

      {drift?.report_available && (
        <>
          <h2 className="section-title" style={{ fontSize: 17, margin: '24px 0 12px' }}>Evidently drift report</h2>
          <iframe title="Evidently sensor drift report" src={`${API_URL}/drift-report`} style={{ width: '100%', minHeight: 600, border: '1px solid var(--border)', borderRadius: 12, background: 'white' }} />
        </>
      )}
    </div>
  );
}
