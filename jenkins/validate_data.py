"""Blocking schema and Deepchecks validation for reference and incoming data."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
REFERENCE_DATA_PATH = BASE_DIR / "data" / "raws" / "maintenance_ref.csv"
NEW_DATA_PATH = BASE_DIR / "data" / "raws" / "new_data.csv"
REPORT_DIR = BASE_DIR / "artifacts" / "jenkins"
REPORT_PATH = REPORT_DIR / "data_validation.json"

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET = "Machine failure"
NUMERIC_FEATURES = FEATURES[1:]
MIN_ROWS = int(os.getenv("MIN_NEW_ROWS", "100"))


def validate(df, min_rows=MIN_ROWS):
    """Return blocking schema and value errors for an AI4I data frame."""
    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]

    errors = []
    if len(df) < min_rows:
        errors.append(f"{len(df)} rows; at least {min_rows} required")
    nulls = df[required].isna().sum()
    errors.extend(f"{column}: {count} missing values" for column, count in nulls.items() if count)

    invalid_types = sorted(set(df["Type"].dropna().astype(str)) - {"L", "M", "H"})
    if invalid_types:
        errors.append(f"Type contains unsupported values: {invalid_types}")
    for column in NUMERIC_FEATURES + [TARGET]:
        values = pd.to_numeric(df[column], errors="coerce")
        if values.isna().sum() > df[column].isna().sum():
            errors.append(f"{column}: contains non-numeric values")
        if not np.isfinite(values.dropna().to_numpy(dtype=float)).all():
            errors.append(f"{column}: contains non-finite values")
    target_values = pd.to_numeric(df[TARGET], errors="coerce")
    if not target_values.dropna().isin([0, 1]).all():
        errors.append(f"{TARGET}: values must be binary 0/1")
    return errors


def run_deepchecks(frame, report_path):
    """Run the blocking Deepchecks data-integrity suite and save its report."""
    from deepchecks.tabular import Dataset
    from deepchecks.suites import data_integrity

    dataset = Dataset(df=frame[FEATURES + [TARGET]], label=TARGET, cat_features=["Type"])
    result = data_integrity().run(dataset)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    result.save_as_html(str(report_path))
    failures = result.get_not_passed_checks()
    return [getattr(check, "name", type(check).__name__) for check in failures]


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if not REFERENCE_DATA_PATH.is_file():
        raise FileNotFoundError(f"Reference dataset not found: {REFERENCE_DATA_PATH}")
    if not NEW_DATA_PATH.is_file():
        raise FileNotFoundError(f"Incoming dataset not found: {NEW_DATA_PATH}")

    reference = pd.read_csv(REFERENCE_DATA_PATH)
    incoming = pd.read_csv(NEW_DATA_PATH)
    errors = validate(reference, min_rows=1)
    errors.extend(f"new_data.csv: {error}" for error in validate(incoming))
    reports = {}
    if not errors:
        reference_failures = run_deepchecks(reference, REPORT_DIR / "deepchecks_reference.html")
        incoming_failures = run_deepchecks(incoming, REPORT_DIR / "deepchecks_new_data.html")
        if reference_failures:
            errors.extend(f"Deepchecks reference: {failure}" for failure in reference_failures)
        if incoming_failures:
            errors.extend(f"Deepchecks new data: {failure}" for failure in incoming_failures)
        reports = {
            "reference_failures": reference_failures,
            "new_data_failures": incoming_failures,
        }

    report = {
        "status": "failed" if errors else "passed",
        "reference_rows": len(reference),
        "new_rows": len(incoming),
        "features": FEATURES,
        "errors": errors,
        "deepchecks": reports,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if errors:
        print(json.dumps(report, indent=2))
        sys.exit("Data validation failed; training is blocked.")
    print("Schema checks and Deepchecks data-integrity suites passed.")


if __name__ == "__main__":
    main()
