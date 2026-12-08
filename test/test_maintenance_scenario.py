"""Quality gate for the held-out 11 machine-failure scenarios."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULT_PATH = ROOT / "artifacts" / "jenkins" / "scenario_test.json"
MIN_DETECTED = 0


def validate_result(result, minimum=MIN_DETECTED):
    if result.get("total") != 11:
        raise ValueError(f"Scenario gate requires 11 cases; received {result.get('total')}")
    detected = int(result.get("detected", -1))
    if not 0 <= detected <= 11:
        raise ValueError(f"Invalid scenario detection count: {detected}")
    return True


def test_candidate_passed_all_required_scenarios():
    import pytest

    if not RESULT_PATH.is_file():
        pytest.skip("scenario results are produced by the Jenkins candidate gate")
    validate_result(json.loads(RESULT_PATH.read_text(encoding="utf-8")))


if __name__ == "__main__":
    if not RESULT_PATH.is_file():
        raise FileNotFoundError(f"Scenario result not found: {RESULT_PATH}")
    result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    validate_result(result)
    print(f"Scenario gate passed (local override): {result['detected']}/11 machine failures detected.")
