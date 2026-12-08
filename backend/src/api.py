"""FastAPI service for industrial machine-failure predictions."""

import io
import json
import logging
import os
import pickle
import secrets
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import List, Literal, Optional, Union

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel, ConfigDict, Field

from preprocessing import PreprocessingMaintenance

load_dotenv()
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = REPO_ROOT / "artifacts" / "mlflow" / "Machine_Failure_Detection" / "1.0.0"
DEFAULT_DRIFT_STATE_DIR = REPO_ROOT / "artifacts" / "jenkins"
DEFAULT_PROMETHEUS_URL = (
    "http://monitoring-kube-prometheus-prometheus.monitoring.svc.cluster.local:9090"
)
DEFAULT_THRESHOLD = 0.5
PREDICTION_WINDOW = 1000

app = FastAPI(
    title="Industrial Predictive Maintenance API",
    description="Machine-failure risk predictions from industrial sensor readings.",
    version="2.0.0",
    root_path="/api",
)

cors_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000,http://predictive-maintenance.local",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in cors_origins.split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PREDICTIONS_TOTAL = Counter(
    "maintenance_predictions_total", "Machine predictions by outcome", ["result"]
)
FAILURE_RATE = Gauge(
    "maintenance_failure_rate_current",
    f"Failure prediction rate in the last {PREDICTION_WINDOW} predictions",
)
PREDICTION_LATENCY = Histogram(
    "maintenance_prediction_latency_seconds",
    "Latency of online machine-failure predictions",
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
)
PREDICTION_ERRORS = Counter(
    "maintenance_prediction_errors_total", "Total prediction errors"
)
BATCH_TOTAL = Counter("maintenance_batch_total", "Total sensor CSV batches")
MODEL_VERSION = Gauge(
    "maintenance_model_version_info",
    "Model version currently serving predictions",
    ["version", "name", "source"],
)
MODEL_LOADED_STATUS = Gauge("maintenance_model_loaded", "Model loaded: 1=yes, 0=no")
DECISION_THRESHOLD = Gauge(
    "maintenance_decision_threshold", "Failure probability decision threshold"
)
HTTP_REQUESTS_TOTAL = Counter(
    "maintenance_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)
HTTP_REQUEST_LATENCY = Histogram(
    "maintenance_http_request_latency_seconds",
    "HTTP request latency",
    ["endpoint"],
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
)
DRIFT_SCORE = Gauge("maintenance_drift_score", "Evidently dataset drift share")
DRIFT_DETECTED_METRIC = Gauge(
    "maintenance_drift_detected", "Drift detected: 1=yes, 0=no"
)
DRIFT_FEATURES_COUNT = Gauge(
    "maintenance_drift_features_count", "Number of drifted sensor features"
)

app.mount("/metrics", make_asgi_app())

model = None
preprocessor = None
model_metadata = {}
decision_threshold = DEFAULT_THRESHOLD
recent_predictions = deque(maxlen=PREDICTION_WINDOW)
drift_state = {
    "drift_detected": False,
    "drift_score": 0.0,
    "drifted_features_count": 0,
    "last_check": None,
    "report_html": None,
    "status": "no_data",
}


def resolve_threshold(metadata: Optional[dict]) -> float:
    """Resolve the configured threshold, then model metadata, then default."""
    forced = os.getenv("FAILURE_THRESHOLD")
    threshold = float(forced) if forced else (
        float(metadata["threshold"])
        if metadata and metadata.get("threshold") is not None
        else DEFAULT_THRESHOLD
    )
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("FAILURE_THRESHOLD must be between 0 and 1")
    return threshold


def require_admin_token(x_api_token: Optional[str] = Header(default=None)):
    expected = os.getenv("API_ADMIN_TOKEN")
    if expected and not secrets.compare_digest(x_api_token or "", expected):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Token")


class MachineInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    machine_type: Literal["L", "M", "H"] = Field(alias="Type")
    air_temperature: float = Field(alias="Air temperature [K]", allow_inf_nan=False)
    process_temperature: float = Field(alias="Process temperature [K]", allow_inf_nan=False)
    rotational_speed: float = Field(alias="Rotational speed [rpm]", allow_inf_nan=False)
    torque: float = Field(alias="Torque [Nm]", allow_inf_nan=False)
    tool_wear: float = Field(alias="Tool wear [min]", allow_inf_nan=False)


class DriftMetricsUpdate(BaseModel):
    drift_detected: bool
    drift_score: float = Field(ge=0.0, le=1.0)
    drifted_features_count: int = Field(ge=0)


@app.on_event("startup")
async def startup_event():
    global model, preprocessor, model_metadata, decision_threshold

    preprocessor = PreprocessingMaintenance()
    model_dir = Path(os.getenv("MODEL_REGISTRY_DIR", str(DEFAULT_MODEL_DIR)))
    model_path = model_dir / "model.pkl"
    logger.info("Loading promoted MLflow champion export from %s", model_dir)
    try:
        with model_path.open("rb") as model_file:
            model = pickle.load(model_file)
        metadata_path = model_dir / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        metadata.setdefault("model_name", "Machine_Failure_Detection")
        metadata.setdefault("version", "1.0.0")
        decision_threshold = resolve_threshold(metadata)
        if not hasattr(model, "predict_proba"):
            raise TypeError("Champion model must implement predict_proba")
        model_metadata = {
            "name": metadata["model_name"],
            "uri": metadata.get("model_uri", "MLflow Registry alias: champion"),
            "loaded_at": datetime.now().isoformat(),
            "source": "mlflow_registry_export",
            "threshold": decision_threshold,
            "metadata": metadata,
        }
        MODEL_LOADED_STATUS.set(1)
        DECISION_THRESHOLD.set(decision_threshold)
        MODEL_VERSION.labels(
            version=str(metadata["version"]),
            name=metadata["model_name"],
            source="mlflow_registry_export",
        ).set(1)
        logger.info("Champion %s v%s loaded at threshold %.3f",
                    metadata["model_name"], metadata["version"], decision_threshold)
    except (
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        EOFError,
        ImportError,
        ModuleNotFoundError,
        pickle.UnpicklingError,
    ):
        model = None
        MODEL_LOADED_STATUS.set(0)
        logger.exception("Champion export could not be loaded; readiness remains degraded")

    state_dir = Path(os.getenv("DRIFT_STATE_DIR", str(DEFAULT_DRIFT_STATE_DIR)))
    result_path = state_dir / "drift_result.txt"
    summary_path = state_dir / "drift_summary.json"
    if result_path.exists() and summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            _apply_drift(
                result_path.read_text(encoding="utf-8").strip().lower() == "true",
                float(summary.get("drift_score", 0.0)),
                int(summary.get("drifted_features", 0)),
                datetime.fromtimestamp(result_path.stat().st_mtime).isoformat(),
            )
        except (OSError, ValueError, json.JSONDecodeError):
            logger.exception("Saved drift state could not be restored")


def _predict(df_input: pd.DataFrame):
    X = preprocessor.preprocess_inference(df_input)
    probabilities = np.asarray(model.predict_proba(X))[:, 1]
    return (probabilities >= decision_threshold).astype(int), probabilities


def _record_predictions(predictions: np.ndarray):
    failures = int(predictions.sum())
    PREDICTIONS_TOTAL.labels(result="failure").inc(failures)
    PREDICTIONS_TOTAL.labels(result="normal").inc(len(predictions) - failures)
    recent_predictions.extend(int(prediction) for prediction in predictions)
    if recent_predictions:
        FAILURE_RATE.set(sum(recent_predictions) / len(recent_predictions))


def _sample_value(metric, suffix="", **labels) -> float:
    for family in metric.collect():
        for sample in family.samples:
            if sample.name.endswith(suffix) and all(
                sample.labels.get(key) == value for key, value in labels.items()
            ):
                return float(sample.value)
    return 0.0


def _counter_sum(counter) -> float:
    return sum(
        sample.value
        for family in counter.collect()
        for sample in family.samples
        if sample.name.endswith("_total")
    )


def histogram_quantile(q: float, histogram) -> float:
    buckets = sorted(
        (float(sample.labels["le"]), sample.value)
        for family in histogram.collect()
        for sample in family.samples
        if sample.name.endswith("_bucket")
    )
    if not buckets or buckets[-1][1] == 0:
        return 0.0
    rank = q * buckets[-1][1]
    lower_bound, lower_count = 0.0, 0.0
    for bound, count in buckets:
        if count >= rank:
            if bound == float("inf"):
                return lower_bound
            if count == lower_count:
                return bound
            return lower_bound + (bound - lower_bound) * (rank - lower_count) / (count - lower_count)
        lower_bound, lower_count = bound, count
    return lower_bound


def _apply_drift(
    drift_detected: bool,
    drift_score: float,
    drifted_features_count: int,
    last_check: str,
):
    drift_state.update(
        drift_detected=drift_detected,
        drift_score=drift_score,
        drifted_features_count=drifted_features_count,
        last_check=last_check,
        status="drift" if drift_detected else "stable",
    )
    DRIFT_SCORE.set(drift_score)
    DRIFT_DETECTED_METRIC.set(1 if drift_detected else 0)
    DRIFT_FEATURES_COUNT.set(drifted_features_count)


@app.get("/")
def read_root():
    return {"message": "Industrial Predictive Maintenance API. Use /docs for API documentation."}


@app.get("/live")
def liveness():
    return {"status": "alive"}


@app.get("/health")
def health_check():
    ready = model is not None and preprocessor is not None
    body = {
        "status": "ok" if ready else "degraded",
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None,
    }
    return JSONResponse(status_code=200 if ready else 503, content=body)


@app.get("/features")
def get_features():
    return {"features": list(PreprocessingMaintenance.FEATURES)}


@app.get("/model-info")
def get_model_info():
    return model_metadata


@app.post("/predict")
async def predict(request: Union[MachineInput, List[MachineInput]]):
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Champion model is not available")

    items = request if isinstance(request, list) else [request]
    started = time.time()
    try:
        frame = pd.DataFrame([item.model_dump(by_alias=True) for item in items])
        predictions, probabilities = _predict(frame)
    except (ValueError, KeyError, TypeError) as exc:
        PREDICTION_ERRORS.inc()
        logger.exception("Invalid sensor prediction request")
        raise HTTPException(status_code=422, detail=f"Invalid sensor readings: {exc}") from exc
    except Exception as exc:
        PREDICTION_ERRORS.inc()
        logger.exception("Machine-failure prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    duration = time.time() - started
    _record_predictions(predictions)
    PREDICTION_LATENCY.observe(duration)
    HTTP_REQUEST_LATENCY.labels(endpoint="/predict").observe(duration)
    HTTP_REQUESTS_TOTAL.labels(method="POST", endpoint="/predict", status="200").inc()
    results = [
        {
            "predicted_failure": int(prediction),
            "failure_probability": round(float(probability), 6),
            "risk_status": "high" if prediction else "normal",
        }
        for prediction, probability in zip(predictions, probabilities)
    ]
    return {"results": results, "threshold": decision_threshold, "count": len(results)}


@app.post("/predictCSV")
async def predict_csv(file: UploadFile = File(...)):
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Champion model is not available")
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="File must be a CSV")
    started = time.time()
    try:
        frame = pd.read_csv(io.BytesIO(await file.read()))
        predictions, probabilities = _predict(frame)
    except (ValueError, KeyError, TypeError) as exc:
        PREDICTION_ERRORS.inc()
        raise HTTPException(status_code=422, detail=f"Invalid sensor CSV: {exc}") from exc
    except Exception as exc:
        PREDICTION_ERRORS.inc()
        logger.exception("Sensor CSV prediction failed")
        raise HTTPException(status_code=500, detail="CSV prediction failed") from exc

    _record_predictions(predictions)
    HTTP_REQUEST_LATENCY.labels(endpoint="/predictCSV").observe(time.time() - started)
    HTTP_REQUESTS_TOTAL.labels(method="POST", endpoint="/predictCSV", status="200").inc()
    BATCH_TOTAL.inc()
    result = frame.copy()
    result["predicted_failure"] = predictions
    result["failure_probability"] = np.round(probabilities, 6)
    result["risk_status"] = np.where(predictions == 1, "high", "normal")
    output = io.StringIO()
    result.to_csv(output, index=False)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=prediction_{file.filename}"},
    )


@app.get("/model-metadata")
def get_model_metadata():
    if model is None:
        raise HTTPException(status_code=503, detail="Champion model is not available")
    metadata = model_metadata.get("metadata", {})
    return {
        "model_name": model_metadata.get("name", "Machine_Failure_Detection"),
        "version": str(metadata.get("version", "1.0.0")),
        "source": model_metadata.get("source", "mlflow_registry_export"),
        "loaded_at": model_metadata.get("loaded_at", ""),
        "mlflow_run_id": metadata.get("run_id", "N/A"),
        "algorithm": metadata.get("algorithm", "unknown"),
        "threshold": decision_threshold,
        "features": list(PreprocessingMaintenance.FEATURES),
    }


@app.get("/drift-status")
def get_drift_status():
    return {
        **{key: value for key, value in drift_state.items() if key != "report_html"},
        "report_available": drift_state["report_html"] is not None,
    }


@app.get("/drift-report", response_class=HTMLResponse)
def get_drift_report():
    if drift_state["report_html"] is None:
        return HTMLResponse(
            content="<h2>No drift report available</h2><p>Run the Jenkins ML pipeline.</p>"
        )
    return HTMLResponse(content=drift_state["report_html"])


@app.post("/update-drift-metrics", dependencies=[Depends(require_admin_token)])
def update_drift_metrics(payload: DriftMetricsUpdate):
    _apply_drift(
        payload.drift_detected,
        payload.drift_score,
        payload.drifted_features_count,
        datetime.now().isoformat(),
    )
    return {"status": "ok", **payload.model_dump()}


@app.post("/upload-drift-report", dependencies=[Depends(require_admin_token)])
async def upload_drift_report(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".html"):
        raise HTTPException(status_code=400, detail="File must be an HTML file")
    drift_state["report_html"] = (await file.read()).decode("utf-8")
    return {"status": "ok", "message": "Evidently report received"}


@app.get("/metrics-summary")
def get_metrics_summary():
    prom_url = os.getenv("PROMETHEUS_URL", DEFAULT_PROMETHEUS_URL)

    def prom_query(query, all_results=False):
        try:
            response = requests.get(
                f"{prom_url}/api/v1/query", params={"query": query}, timeout=3
            )
            response.raise_for_status()
            results = response.json().get("data", {}).get("result", [])
        except (requests.RequestException, ValueError):
            logger.warning("Prometheus query failed: %s", query, exc_info=True)
            return [] if all_results else 0
        return results if all_results else (
            float(results[0]["value"][1]) if results else 0
        )

    namespace = 'namespace="predictive-maintenance"'
    latency_count = _sample_value(PREDICTION_LATENCY, "_count")
    latency_sum = _sample_value(PREDICTION_LATENCY, "_sum")
    cpu = prom_query(
        f"sum(rate(container_cpu_usage_seconds_total{{{namespace}}}[5m])) by (pod)",
        all_results=True,
    )
    memory = prom_query(
        f"sum(container_memory_working_set_bytes{{{namespace}}}) by (pod)",
        all_results=True,
    )
    return {
        "failure_rate": _sample_value(FAILURE_RATE),
        "predictions_failure": _sample_value(PREDICTIONS_TOTAL, "_total", result="failure"),
        "predictions_normal": _sample_value(PREDICTIONS_TOTAL, "_total", result="normal"),
        "prediction_latency_avg": latency_sum / latency_count if latency_count else 0.0,
        "prediction_latency_p50": histogram_quantile(0.50, PREDICTION_LATENCY),
        "prediction_latency_p95": histogram_quantile(0.95, PREDICTION_LATENCY),
        "prediction_latency_p99": histogram_quantile(0.99, PREDICTION_LATENCY),
        "prediction_errors": _counter_sum(PREDICTION_ERRORS),
        "decision_threshold": decision_threshold,
        "model_loaded": _sample_value(MODEL_LOADED_STATUS),
        "drift_score": _sample_value(DRIFT_SCORE),
        "drift_detected": _sample_value(DRIFT_DETECTED_METRIC),
        "drift_features_count": _sample_value(DRIFT_FEATURES_COUNT),
        "http_requests_total": _counter_sum(HTTP_REQUESTS_TOTAL),
        "k8s_running_pods": int(
            prom_query(f'sum(kube_pod_status_phase{{{namespace}, phase="Running"}} == 1) or vector(0)')
        ),
        "k8s_pending_pods": int(
            prom_query(f'sum(kube_pod_status_phase{{{namespace}, phase="Pending"}} == 1) or vector(0)')
        ),
        "k8s_failed_pods": int(
            prom_query(f'sum(kube_pod_status_phase{{{namespace}, phase="Failed"}} == 1) or vector(0)')
        ),
        "k8s_restart_pods": int(
            prom_query(f"sum(kube_pod_container_status_restarts_total{{{namespace}}})")
        ),
        "k8s_cpu_by_pod": {
            result["metric"].get("pod", "?"): float(result["value"][1]) for result in cpu
        },
        "k8s_mem_by_pod": {
            result["metric"].get("pod", "?"): float(result["value"][1]) for result in memory
        },
    }
