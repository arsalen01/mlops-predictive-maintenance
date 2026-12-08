"""Create a reproducible sensor batch with feature drift for pipeline demos."""

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
REFERENCE_PATH = BASE_DIR / "data" / "raws" / "maintenance_ref.csv"
NEW_DATA_PATH = BASE_DIR / "data" / "raws" / "new_data.csv"


def simulate_drift(frame, random_state=42):
    rng = np.random.default_rng(random_state)
    result = frame.copy()
    result["Air temperature [K]"] += rng.normal(3.0, 0.5, len(result))
    result["Process temperature [K]"] += rng.normal(3.5, 0.5, len(result))
    result["Rotational speed [rpm]"] *= rng.uniform(0.75, 0.9, len(result))
    result["Torque [Nm]"] *= rng.uniform(1.1, 1.4, len(result))
    result["Tool wear [min]"] = np.minimum(
        result["Tool wear [min]"] + rng.integers(10, 50, len(result)), 253
    )
    return result


def main():
    if not REFERENCE_PATH.is_file():
        raise FileNotFoundError(f"Reference dataset not found: {REFERENCE_PATH}")
    reference = pd.read_csv(REFERENCE_PATH)
    sample = reference.sample(n=min(5000, len(reference)), random_state=42)
    generated = simulate_drift(sample)
    NEW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    generated.to_csv(NEW_DATA_PATH, index=False)
    print(f"Wrote {len(generated)} drifted rows to {NEW_DATA_PATH}")


if __name__ == "__main__":
    main()
