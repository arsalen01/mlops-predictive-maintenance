const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

export interface PredictRequest {
  Type: 'L' | 'M' | 'H';
  'Air temperature [K]': number;
  'Process temperature [K]': number;
  'Rotational speed [rpm]': number;
  'Torque [Nm]': number;
  'Tool wear [min]': number;
}

export interface PredictionResult {
  predicted_failure: 0 | 1;
  failure_probability: number;
  risk_status: 'normal' | 'high';
}

export interface PredictionResponse {
  results: PredictionResult[];
  threshold: number;
  count: number;
}

export interface BatchResponse {
  total: number;
  failures_detected: number;
  results: Array<PredictionResult & { index: number }>;
  csv_url: string;
}

async function ensureOk(response: Response, action: string): Promise<void> {
  if (!response.ok) {
    throw new Error(`${action} failed: ${await response.text()}`);
  }
}

export async function predictMachine(data: PredictRequest): Promise<PredictionResult> {
  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
  await ensureOk(response, 'Prediction');
  const result = await response.json() as PredictionResponse;
  if (!result.results?.[0]) throw new Error('Prediction API returned no result');
  return result.results[0];
}

export async function predictBatch(file: File): Promise<BatchResponse> {
  const formData = new FormData();
  formData.append('file', file);
  const response = await fetch(`${API_BASE_URL}/predictCSV`, {
    method: 'POST',
    body: formData,
  });
  await ensureOk(response, 'CSV prediction');

  const text = await response.text();
  const lines = text.trim().split(/\r?\n/);
  const headers = lines[0]?.split(',') ?? [];
  const predictionIndex = headers.indexOf('predicted_failure');
  const probabilityIndex = headers.indexOf('failure_probability');
  if (predictionIndex < 0 || probabilityIndex < 0) {
    throw new Error('Prediction CSV is missing output columns');
  }
  const results = lines.slice(1).map((line, index) => {
    const values = line.split(',');
    const prediction = Number(values[predictionIndex]) as 0 | 1;
    return {
      index: index + 1,
      predicted_failure: prediction,
      failure_probability: Number(values[probabilityIndex]),
      risk_status: prediction === 1 ? 'high' as const : 'normal' as const,
    };
  });
  const csvUrl = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
  return {
    total: results.length,
    failures_detected: results.filter(result => result.predicted_failure === 1).length,
    results,
    csv_url: csvUrl,
  };
}

export async function getMetricsSummary() {
  const response = await fetch(`${API_BASE_URL}/metrics-summary`);
  await ensureOk(response, 'Metrics request');
  return response.json();
}

export async function checkHealth() {
  const response = await fetch(`${API_BASE_URL}/health`);
  return response.json();
}

export async function getModelInfo() {
  const response = await fetch(`${API_BASE_URL}/model-info`);
  return response.json();
}
