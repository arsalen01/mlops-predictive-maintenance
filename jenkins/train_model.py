"""Train four maintenance classifiers and log reproducible MLflow candidates."""

import json
import os
import pickle
import sys
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "notebooks"))
from project_setup import dvc_versions, git_commit, setup_mlflow

REFERENCE_PATH = BASE_DIR / "data" / "raws" / "maintenance_ref.csv"
NEW_DATA_PATH = BASE_DIR / "data" / "raws" / "new_data.csv"
SCENARIO_PATH = BASE_DIR / "artifacts" / "jenkins" / "scenario_cases.json"
FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET = "Machine failure"
RANDOM_STATE = 42


def load_training_data():
    frames = [pd.read_csv(REFERENCE_PATH)]
    if NEW_DATA_PATH.is_file():
        frames.append(pd.read_csv(NEW_DATA_PATH))
    data = pd.concat(frames, ignore_index=True)
    missing = sorted(set(FEATURES + [TARGET]) - set(data.columns))
    if missing:
        raise ValueError(f"Training data is missing columns: {missing}")
    data = data.loc[:, FEATURES + [TARGET]].dropna().drop_duplicates()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="raise").astype(int)
    if not data[TARGET].isin([0, 1]).all():
        raise ValueError(f"{TARGET} must be binary")
    return data[FEATURES], data[TARGET]


def find_best_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    index = int(np.argmax(f1[:-1]))
    return float(thresholds[index]), float(f1[index])


def candidate_models(positive_weight):
    return {
        "LightGBM": LGBMClassifier(
            n_estimators=250, learning_rate=0.05, class_weight="balanced",
            random_state=RANDOM_STATE, verbosity=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.05,
            scale_pos_weight=positive_weight, eval_metric="logloss",
            n_jobs=4, random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE,
        ),
    }


def main():
    X, y = load_training_data()
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_holdout, y_holdout, test_size=0.5, random_state=RANDOM_STATE, stratify=y_holdout
    )

    positive_weight = (len(y_train) - int(y_train.sum())) / max(int(y_train.sum()), 1)
    batch = os.getenv("BUILD_TAG", f"local-{int(time.time())}")
    batch_path = BASE_DIR / "artifacts" / "jenkins" / "ct_batch.txt"
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    batch_path.write_text(batch, encoding="utf-8")
    experiment = setup_mlflow(os.getenv("MLFLOW_EXPERIMENT_NAME", "machine_failure_detection"))
    common_preprocessor = ColumnTransformer(
        [
            ("type", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
            ("sensors", StandardScaler(), FEATURES[1:]),
        ]
    )
    scenario_rows = X_test.loc[y_test.astype(int) == 1]
    if len(scenario_rows) < 11:
        raise ValueError(f"Scenario gate requires 11 held-out failures; found {len(scenario_rows)}")
    SCENARIO_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCENARIO_PATH.write_text(
        json.dumps(scenario_rows.sample(n=11, random_state=2020).to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )

    for name, estimator in candidate_models(positive_weight).items():
        pipeline = Pipeline(
            [("preprocessor", common_preprocessor), ("classifier", estimator)]
        )
        started = time.monotonic()
        with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=name) as run:
            pipeline.fit(X_train, y_train)
            valid_probability = pipeline.predict_proba(X_valid)[:, 1]
            threshold, f1 = find_best_threshold(y_valid, valid_probability)
            test_probability = pipeline.predict_proba(X_test)[:, 1]
            mlflow.log_params(
                {
                    "model_name": name,
                    "decision_threshold": threshold,
                    "data_source": "maintenance_ref.csv + new_data.csv",
                    "n_train_rows": len(X_train),
                    "n_features": len(FEATURES),
                }
            )
            mlflow.log_metrics(
                {
                    "val_pr_auc": average_precision_score(y_valid, valid_probability),
                    "val_roc_auc": roc_auc_score(y_valid, valid_probability),
                    "val_recall": recall_score(y_valid, valid_probability >= threshold, zero_division=0),
                    "val_f1_at_best_threshold": f1,
                    "val_best_threshold": threshold,
                    "test_pr_auc": average_precision_score(y_test, test_probability),
                    "test_roc_auc": roc_auc_score(y_test, test_probability),
                    "training_time_seconds": time.monotonic() - started,
                }
            )
            mlflow.set_tags(
                {
                    "stage": "continuous_training",
                    "ct_batch": batch,
                    "model_name": name,
                    "git_commit": git_commit() or "unknown",
                    **dvc_versions(),
                }
            )
            mlflow.sklearn.log_model(
                pipeline, artifact_path="model", input_example=X_train.head(3)
            )
            print(f"Logged {name}: run_id={run.info.run_id}")


if __name__ == "__main__":
    main()
