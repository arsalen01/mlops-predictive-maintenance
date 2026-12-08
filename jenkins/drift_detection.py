"""Measure sensor drift; more than 30% drifted features trigger retraining."""

import json
import os
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

BASE_DIR = Path(__file__).resolve().parent.parent
REFERENCE_DATA_PATH = BASE_DIR / "data" / "raws" / "maintenance_ref.csv"
NEW_DATA_PATH = BASE_DIR / "data" / "raws" / "new_data.csv"
OUTPUT_DIR = BASE_DIR / "artifacts" / "jenkins"
REPORT_PATH = OUTPUT_DIR / "drift_report.html"
FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.3"))


def load_data(path):
    return pd.read_csv(path, usecols=FEATURES)


def write_outputs(drift_detected, drift_share, drifted):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "drift_result.txt").write_text(
        "true" if drift_detected else "false", encoding="utf-8"
    )
    (OUTPUT_DIR / "drift_summary.json").write_text(
        json.dumps(
            {
                "drift_detected": drift_detected,
                "drift_score": round(float(drift_share), 4),
                "drifted_features": int(drifted),
                "features": FEATURES,
                "threshold": DRIFT_THRESHOLD,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main():
    if not 0 <= DRIFT_THRESHOLD <= 1:
        raise ValueError("DRIFT_THRESHOLD must be between 0 and 1")
    for path in (REFERENCE_DATA_PATH, NEW_DATA_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Drift input is missing: {path}")

    reference = load_data(REFERENCE_DATA_PATH)
    current = load_data(NEW_DATA_PATH)
    snapshot = Report([DataDriftPreset()]).run(current, reference)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(REPORT_PATH))

    drift_share, drifted = 0.0, 0
    for metric in snapshot.dict().get("metrics", []):
        if "DriftedColumnsCount" in metric.get("metric_name", ""):
            value = metric.get("value", {})
            drift_share = float(value.get("share", 0.0))
            drifted = int(value.get("count", 0))
            break
    detected = drift_share > DRIFT_THRESHOLD
    write_outputs(detected, drift_share, drifted)
    print(
        f"Drifted {drifted}/{len(FEATURES)} features ({drift_share:.1%}); "
        f"threshold is >{DRIFT_THRESHOLD:.0%}; retraining={detected}"
    )


if __name__ == "__main__":
    main()
