"""Input validation shared by the API and predictive-maintenance model."""

import numpy as np
import pandas as pd


class PreprocessingMaintenance:
    FEATURES = (
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    )
    CATEGORICAL_FEATURES = ("Type",)
    NUMERICAL_FEATURES = FEATURES[1:]
    TYPES = {"L", "M", "H"}

    def preprocess_inference(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [feature for feature in self.FEATURES if feature not in frame.columns]
        if missing:
            raise ValueError(f"Missing required sensor columns: {', '.join(missing)}")

        result = frame.loc[:, list(self.FEATURES)].copy()
        result["Type"] = result["Type"].astype(str)
        invalid_types = sorted(set(result["Type"].dropna()) - self.TYPES)
        if invalid_types or result["Type"].isna().any():
            raise ValueError(f"Type must be one of {sorted(self.TYPES)}")

        for feature in self.NUMERICAL_FEATURES:
            result[feature] = pd.to_numeric(result[feature], errors="raise")
        values = result.loc[:, self.NUMERICAL_FEATURES].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Sensor readings must be finite numbers")
        return result
