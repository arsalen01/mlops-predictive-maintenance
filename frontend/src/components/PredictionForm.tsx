'use client';

import { useState } from 'react';
import { predictMachine, PredictRequest, PredictionResult } from '@/services/api';
import StatusCard from './StatusCard';

type NumericSensor = Exclude<keyof PredictRequest, 'Type'>;

const numericSensors: Array<{ key: NumericSensor; label: string; step: number }> = [
  { key: 'Air temperature [K]', label: 'Air temperature (K)', step: 0.1 },
  { key: 'Process temperature [K]', label: 'Process temperature (K)', step: 0.1 },
  { key: 'Rotational speed [rpm]', label: 'Rotational speed (rpm)', step: 1 },
  { key: 'Torque [Nm]', label: 'Torque (Nm)', step: 0.1 },
  { key: 'Tool wear [min]', label: 'Tool wear (minutes)', step: 1 },
];

export default function PredictionForm() {
  const [form, setForm] = useState<PredictRequest>({
    Type: 'M',
    'Air temperature [K]': 300.0,
    'Process temperature [K]': 310.0,
    'Rotational speed [rpm]': 1500,
    'Torque [Nm]': 40,
    'Tool wear [min]': 100,
  });
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const setSensor = (key: NumericSensor, value: number) => {
    setForm(previous => ({ ...previous, [key]: value }));
  };

  const handleSubmit = async () => {
    setLoading(true);
    setResult(null);
    setError(null);
    try {
      setResult(await predictMachine(form));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Prediction failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="card" style={{ padding: 32, maxWidth: 900, margin: '0 auto' }}>
      <div className="form-grid">
        <div className="form-group">
          <label className="form-label" htmlFor="machine-type">Machine type</label>
          <select
            id="machine-type"
            className="form-select"
            value={form.Type}
            onChange={event => setForm(previous => ({ ...previous, Type: event.target.value as PredictRequest['Type'] }))}
          >
            <option value="L">L — Low</option>
            <option value="M">M — Medium</option>
            <option value="H">H — High</option>
          </select>
        </div>
        {numericSensors.map(sensor => (
          <div className="form-group" key={sensor.key}>
            <label className="form-label" htmlFor={sensor.key}>{sensor.label}</label>
            <input
              id={sensor.key}
              className="form-input"
              type="number"
              step={sensor.step}
              value={form[sensor.key]}
              onChange={event => setSensor(sensor.key, Number(event.target.value))}
            />
          </div>
        ))}
      </div>

      <div style={{ marginTop: 32 }}>
        <button className="btn-primary" onClick={handleSubmit} disabled={loading}>
          {loading ? <span className="spinner" /> : null}
          {loading ? 'Assessing machine...' : 'Assess failure risk'}
        </button>
      </div>

      {error && <div className="alert alert-error" style={{ marginTop: 24 }}>⚠ {error}</div>}
      {result && (
        <div style={{ marginTop: 24 }}>
          <StatusCard
            isFailure={result.predicted_failure === 1}
            probability={result.failure_probability}
            riskStatus={result.risk_status}
          />
        </div>
      )}
    </div>
  );
}
