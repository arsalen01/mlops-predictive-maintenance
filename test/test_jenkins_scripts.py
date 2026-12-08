"""Unit tests for Jenkins candidate promotion and industrial data validation."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "jenkins"))

from register_best_model import decide_promotion
from validate_data import validate


def valid_frame(size=20):
    return pd.DataFrame(
        {
            "Type": ["L", "M", "H", "M"] * (size // 4),
            "Air temperature [K]": [300.0] * size,
            "Process temperature [K]": [310.0] * size,
            "Rotational speed [rpm]": [1500.0] * size,
            "Torque [Nm]": [40.0] * size,
            "Tool wear [min]": [100] * size,
            "Machine failure": [0] * (size - 1) + [1],
        }
    )


def test_promotion_without_champion():
    promoted, _ = decide_promotion("run-b", 0.80, None, None)
    assert promoted


def test_promotion_only_when_challenger_improves():
    assert decide_promotion("run-b", 0.85, "run-a", 0.80)[0]
    assert not decide_promotion("run-b", 0.79, "run-a", 0.80)[0]
    assert not decide_promotion("run-b", 0.80, "run-a", 0.80)[0]


def test_promotion_margin_is_respected():
    assert not decide_promotion("run-b", 0.805, "run-a", 0.80, min_improvement=0.01)[0]
    assert decide_promotion("run-b", 0.82, "run-a", 0.80, min_improvement=0.01)[0]


def test_same_run_is_not_promoted_twice():
    assert not decide_promotion("run-a", 0.90, "run-a", 0.90)[0]


def test_failed_scenario_gate_never_promotes_challenger():
    promoted, reason = decide_promotion(
        "run-b", 0.99, None, None, scenario_passed=False
    )
    assert not promoted
    assert "scenario gate failed" in reason


def test_valid_sensor_data_passes():
    assert validate(valid_frame(), min_rows=10) == []


def test_missing_sensor_column_blocks_pipeline():
    errors = validate(valid_frame().drop(columns=["Torque [Nm]"]), min_rows=10)
    assert errors and "missing columns" in errors[0]


def test_corrupt_sensor_values_are_reported():
    frame = valid_frame()
    frame.loc[0, "Type"] = "X"
    frame.loc[1, "Rotational speed [rpm]"] = float("inf")
    frame.loc[2, "Machine failure"] = 2
    errors = " | ".join(validate(frame, min_rows=10))
    for expected in ["Type", "Rotational speed [rpm]", "Machine failure"]:
        assert expected in errors


def test_too_few_rows_blocks_pipeline():
    assert validate(valid_frame(4), min_rows=10)
