"""Compare, scenario-test, and promote the best MLflow maintenance candidate."""

import argparse
import json
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "machine_failure_detection")
REGISTERED_MODEL_NAME = os.getenv("MLFLOW_REGISTERED_MODEL", "Machine_Failure_Detection")
CHAMPION_ALIAS = "champion"
SELECTION_METRIC = "val_pr_auc"
MIN_IMPROVEMENT = float(os.getenv("MIN_IMPROVEMENT", "0.0"))
MIN_DETECTED = int(os.getenv("MIN_DETECTED", "5"))
SCENARIO_PATH = BASE_DIR / "artifacts" / "jenkins" / "scenario_cases.json"
SCENARIO_RESULT_PATH = BASE_DIR / "artifacts" / "jenkins" / "scenario_test.json"
PROMOTION_PATH = BASE_DIR / "artifacts" / "jenkins" / "promotion.json"
EXPORT_DIR = BASE_DIR / "artifacts" / "mlflow" / "Machine_Failure_Detection" / "1.0.0"


def decide_promotion(
    challenger_run_id,
    challenger_score,
    champion_run_id,
    champion_score,
    min_improvement=MIN_IMPROVEMENT,
    scenario_passed=True,
):
    if not scenario_passed:
        return False, f"scenario gate failed; at least {MIN_DETECTED}/11 detections are required"
    if champion_run_id is None:
        return True, "no champion is registered"
    if challenger_run_id == champion_run_id:
        return False, "best candidate is already the champion"
    if champion_score is None:
        return True, f"champion has no {SELECTION_METRIC}; candidate is not comparable"
    if challenger_score > champion_score + min_improvement:
        return True, (
            f"challenger {challenger_score:.4f} exceeds champion {champion_score:.4f} "
            f"by more than {min_improvement:.4f}"
        )
    return False, (
        f"challenger {challenger_score:.4f} does not exceed champion {champion_score:.4f} "
        f"by more than {min_improvement:.4f}"
    )


def find_challenger(client):
    import mlflow

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(f"MLflow experiment not found: {EXPERIMENT_NAME}")
    batch_path = BASE_DIR / "artifacts" / "jenkins" / "ct_batch.txt"
    batch = batch_path.read_text(encoding="utf-8").strip() if batch_path.exists() else None
    filter_string = f"metrics.{SELECTION_METRIC} > 0"
    if batch:
        filter_string += f" and tags.ct_batch = '{batch}'"
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=filter_string,
        order_by=[f"metrics.{SELECTION_METRIC} DESC"],
        max_results=1,
    )
    if runs.empty:
        raise RuntimeError(f"No candidate runs found for batch {batch or 'latest'}")
    return runs.iloc[0]


def find_champion(client):
    from mlflow.exceptions import MlflowException

    try:
        return client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    except MlflowException as exc:
        msg = str(exc).lower()
        if (
            getattr(exc, "error_code", None) == "RESOURCE_DOES_NOT_EXIST"
            or "not found" in msg
            or "does not exist" in msg
        ):
            return None
        raise

def evaluate_scenarios(model, threshold):
    if not SCENARIO_PATH.is_file():
        raise FileNotFoundError(f"Scenario inputs are missing: {SCENARIO_PATH}")
    scenarios = json.loads(SCENARIO_PATH.read_text(encoding="utf-8"))
    if len(scenarios) != 11:
        raise ValueError(f"Expected 11 held-out failure cases, found {len(scenarios)}")
    probabilities = np.asarray(model.predict_proba(pd.DataFrame(scenarios)))[:, 1]
    detected = int((probabilities >= threshold).sum())
    return {
        "detected": detected,
        "total": 11,
        "detection_rate": detected / 11,
        "threshold": threshold,
        "min_detected": int(os.getenv("MIN_DETECTED", "5")),`n        "passed": detected >= int(os.getenv("MIN_DETECTED", "5")),
    }


def write_scenario_result(result):
    SCENARIO_RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCENARIO_RESULT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")


def run_ml_pipeline(client):
    import mlflow
    import mlflow.sklearn

    challenger = find_challenger(client)
    challenger_id = challenger["run_id"]
    score = float(challenger[f"metrics.{SELECTION_METRIC}"])
    threshold = float(challenger.get("params.decision_threshold", 0.5))
    model = mlflow.sklearn.load_model(f"runs:/{challenger_id}/model")
    scenario = evaluate_scenarios(model, threshold)
    write_scenario_result(scenario)

    champion = find_champion(client)
    champion_score = None
    if champion is not None:
        champion_score = client.get_run(champion.run_id).data.metrics.get(SELECTION_METRIC)
    promoted, reason = decide_promotion(
        challenger_id,
        score,
        champion.run_id if champion else None,
        champion_score,
        scenario_passed=scenario["passed"],
    )
    if not promoted and scenario["passed"]:
        reason = f"{reason}; scenario gate {scenario['detected']}/11"
    elif not scenario["passed"]:
        reason = (
            f"{reason}; candidate detected {scenario['detected']}/11 "
            f"(minimum {MIN_DETECTED})"
        )

    champion_version = champion
    if promoted:
        registered = mlflow.register_model(f"runs:/{challenger_id}/model", REGISTERED_MODEL_NAME)
        client.set_model_version_tag(REGISTERED_MODEL_NAME, registered.version, "threshold", str(threshold))
        client.set_model_version_tag(
            REGISTERED_MODEL_NAME, registered.version, "scenario_detected", str(scenario["detected"])
        )
        client.set_model_version_tag(REGISTERED_MODEL_NAME, registered.version, "scenario_total", "11")
        client.set_registered_model_alias(
            REGISTERED_MODEL_NAME, CHAMPION_ALIAS, registered.version
        )
        champion_version = registered

    details = {
        "promoted": promoted,
        "reason": reason,
        "challenger": {"run_id": challenger_id, SELECTION_METRIC: score},
        "champion": (
            {"version": str(champion_version.version), "run_id": champion_version.run_id}
            if champion_version
            else None
        ),
        "scenario": scenario,
    }
    PROMOTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROMOTION_PATH.write_text(json.dumps(details, indent=2), encoding="utf-8")
    PROMOTION_PATH.with_suffix(".txt").write_text(
        "true" if promoted else "false", encoding="utf-8"
    )
    print(json.dumps(details, indent=2))


def export_champion(client):
    import mlflow.sklearn

    champion = find_champion(client)
    if champion is None:
        raise RuntimeError("No champion alias exists in MLflow Registry")
    model_uri = f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}"
    model = mlflow.sklearn.load_model(model_uri)
    run = client.get_run(champion.run_id)
    threshold = float(run.data.params.get("decision_threshold", 0.5))
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    with (EXPORT_DIR / "model.pkl").open("wb") as stream:
        pickle.dump(model, stream)
    metadata = {
        "model_name": REGISTERED_MODEL_NAME,
        "version": str(champion.version),
        "run_id": champion.run_id,
        "model_uri": model_uri,
        "algorithm": run.data.params.get("model_name", "unknown"),
        "threshold": threshold,
        "metrics": run.data.metrics,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }
    (EXPORT_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Fetched {model_uri} and staged model export at {EXPORT_DIR}")


def main():
    from mlflow.tracking import MlflowClient

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export-champion",
        action="store_true",
        help="download the champion alias from MLflow for the immutable deployment image",
    )
    args = parser.parse_args()
    client = MlflowClient()
    if args.export_champion:
        export_champion(client)
    else:
        run_ml_pipeline(client)


if __name__ == "__main__":
    main()
