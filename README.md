# Industrial Predictive Maintenance

An end-to-end MLOps platform for AI4I 2020 machine-failure detection. It retains the original
project architecture and operating stack: DVC/DagsHub, MLflow, Jenkins, FastAPI, Next.js,
Docker, Kubernetes, Prometheus, Pushgateway, Evidently, Deepchecks, and Alertmanager-to-Slack.

The model uses six inputs: `Type`, `Air temperature [K]`, `Process temperature [K]`,
`Rotational speed [rpm]`, `Torque [Nm]`, and `Tool wear [min]`. The binary target is
`Machine failure` (`0` = normal, `1` = failure).

## Architecture and workflows

```mermaid
flowchart LR
  DVC[DVC + DagsHub: maintenance_ref.csv and new_data.csv]
  JML[Jenkins ML pipeline]
  DC[Blocking Deepchecks validation]
  ED[Evidently drift check: >30%]
  ML[Four-model training and Champion/Challenger]
  SG[11 held-out failure scenarios: >=9 required]
  REG[MLflow Registry: champion alias]
  JD[Jenkins deploy pipeline]
  IMG[Immutable build-commit Docker images]
  K8S[Kubernetes: predictive-maintenance]
  API[FastAPI prediction and metrics]
  UI[Next.js dashboard]
  PG[Prometheus + Pushgateway]
  SL[Alertmanager -> Slack]

  DVC --> JML --> DC --> ED
  ED -->|drift > 30%| ML --> SG --> REG
  REG --> JD --> IMG --> K8S
  K8S --> API
  UI --> API
  API --> PG --> SL
  JML --> PG
```

### Data and model pipeline

1. DVC restores both the reference population and the current labeled batch.
2. Deepchecks schema/value validation and data-integrity suites are blocking.
3. Evidently compares the six sensor-feature distributions. A drift share **greater than 30%**
   triggers continuous training.
4. Jenkins trains LightGBM, XGBoost, Random Forest, and Logistic Regression candidates and logs
   validation/test metrics and sklearn pipelines to the `machine_failure_detection` MLflow
   experiment.
5. The top validation PR-AUC challenger is compared with the current MLflow `champion`. Before
   changing the alias, the candidate must detect at least 9 of 11 held-out machine failures.
6. Jenkins publishes drift metrics to `/update-drift-metrics` and CI/scenario outcomes to
   Prometheus Pushgateway.

### Deployment and serving

The deploy pipeline resolves `models:/Machine_Failure_Detection@champion` from MLflow Registry,
stages that exact registry model for the image build, and builds backend/frontend images tagged
with `<build-number>-<commit-sha>`. It deploys with `kubectl set image`; failed rollouts call
`kubectl rollout undo`. Kubernetes resources live in namespace `predictive-maintenance`.

FastAPI serves `/predict`, `/predictCSV`, `/metrics`, `/metrics-summary`, `/drift-status`,
`/drift-report`, and the protected `/update-drift-metrics` endpoint. Prometheus scrapes `/metrics`;
Alertmanager routes maintenance alerts to Slack.

## Repository layout

```text
.dvc/                 DVC configuration
backend/              FastAPI service and Dockerfile
frontend/              Next.js dashboard and Dockerfile
jenkins/               ML/deploy pipelines and automation scripts
k8s/                   application, namespace, ingress, monitoring, and alert manifests
notebooks/             EDA, preprocessing, model training, and MLflow registry
test/                  API, promotion, validation, and scenario-gate tests
testing/               Deepchecks suite and isolated dependencies
docker-compose.yml     local API + frontend stack
.env.example           environment-variable template
requirements.txt       Python training/API dependencies
```

The existing `slides/` folder is retained as part of the source project; it is not used by the
maintenance application workflows.

## Dataset setup and DVC

1. Download **AI4I 2020 Predictive Maintenance Dataset** (`ai4i2020.csv`) from Kaggle.
2. Put the CSV at `data/raws/maintenance_ref.csv`. Ensure it has the six sensor columns and
   `Machine failure`; keep the original failure-mechanism fields if present, but the model drops
   them to prevent target leakage.
3. Create an incoming labeled batch at `data/raws/new_data.csv`. For a drift demonstration:

   ```bash
   python jenkins/simulate_new_data.py
   ```

4. Configure the DagsHub DVC remote in `.dvc/config.local` and add/push the datasets:

   ```bash
   dvc add data/raws/maintenance_ref.csv data/raws/new_data.csv
   dvc push
   git add data/raws/maintenance_ref.csv.dvc data/raws/new_data.csv.dvc data/raws/.gitignore
   git commit -m "data: track AI4I maintenance datasets"
   ```

Do not commit the CSV contents or credentials. Jenkins expects both DVC-tracked paths to exist.
Set `MIN_NEW_ROWS` if your incoming batch is smaller than the default of 100 rows.

## Local model workflow

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env       # Windows PowerShell
# cp .env.example .env       # macOS/Linux
```

Configure DagsHub/MLflow credentials in `.env`. For a local-only MLflow server, leave
`MLFLOW_TRACKING_URI` empty. Run notebooks 01 through 04 in order:

```text
notebooks/01_eda.ipynb
notebooks/02_preprocessing.ipynb
notebooks/03_maintenance_failure_modeling.ipynb
notebooks/04_mlflow_tracking.ipynb
```

Notebook 04 promotes only a challenger that passes the 9/11 gate. To run the blocking data
integrity checks interactively, use a separate Python environment:

```bash
python -m venv .venv-deepchecks
# activate it, then:
pip install -r testing/requirements-deepchecks.txt
jupyter lab testing/deepchecks.ipynb
```

## Local API and dashboard

The local API image expects a fresh export of the registry champion; it does not use a model
checked into the repository:

```bash
python jenkins/register_best_model.py --export-champion
docker compose up --build
```

Open the dashboard at `http://localhost:3000` and API docs at `http://localhost:8000/docs`.
The single-machine request body uses the dataset column names:

```json
{
  "Type": "M",
  "Air temperature [K]": 300.0,
  "Process temperature [K]": 310.0,
  "Rotational speed [rpm]": 1500,
  "Torque [Nm]": 40.0,
  "Tool wear [min]": 100
}
```

`/predict` returns `predicted_failure`, `failure_probability`, and `risk_status` for each input.
`/predictCSV` requires the six sensor columns and returns the original columns plus prediction
outputs. The threshold is read from model metadata unless `FAILURE_THRESHOLD` is set.

## Jenkins and Kubernetes setup

Configure Jenkins credentials:

| Credential ID | Type | Used by |
|---|---|---|
| `dagshub-token` | Secret text | DVC and MLflow |
| `dockerhub-credentials` | Username/password | Docker image push |
| `maintenance-api-admin-token` | Secret text, optional | Protected API write endpoints |

Set the DagsHub owner/repository and Docker Hub image prefix in both Jenkinsfiles. Build Jenkins
with `jenkins/Dockerfile`, which provisions the training/Evidently and isolated Deepchecks
environments. Configure the Jenkins jobs to use `jenkins/Jenkinsfile.ml.txt` and
`jenkins/Jenkinsfile.deploy.txt`. The ML job triggers `predictive-maintenance-deploy-pipeline`
only after drift, model improvement, and the scenario gate pass.

Apply the namespace and application resources:

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/
kubectl apply -f k8s/backend/
kubectl apply -f k8s/frontend/
kubectl apply -f k8s/monitoring/
```

Set up the optional backend secret in the `predictive-maintenance` namespace:

```bash
kubectl create secret generic maintenance-api-secrets \
  -n predictive-maintenance \
  --from-literal=API_ADMIN_TOKEN="<same-token-as-Jenkins>"
```

Set `SLACK_WEBHOOK_URL` in the operator environment and apply
`k8s/monitoring/alertmanager-config.template.yaml` with `envsubst` as described in that file.
The ingress hosts are `predictive-maintenance.local` and `api.predictive-maintenance.local`.

## Tests and operational checks

```bash
pytest -q test/
python test/test_maintenance_scenario.py
# Run schema + Deepchecks validation from the isolated Deepchecks environment.
# Activate .venv-deepchecks first.
python jenkins/validate_data.py
# Run drift detection from the main requirements environment (includes Evidently).
python jenkins/drift_detection.py
```

The direct scenario command requires `artifacts/jenkins/scenario_test.json`, created by the
candidate-registration step. Jenkins stops before promotion if the candidate detects fewer than
9 of its 11 held-out failure examples.

Useful configuration:

| Variable | Default | Purpose |
|---|---:|---|
| `MLFLOW_EXPERIMENT_NAME` | `machine_failure_detection` | MLflow experiment |
| `MLFLOW_REGISTERED_MODEL` | `Machine_Failure_Detection` | Registry model |
| `DRIFT_THRESHOLD` | `0.3` | Retrain only when drift share is greater than this |
| `MIN_DETECTED` | `9` | Minimum held-out failures detected out of 11 |
| `MIN_IMPROVEMENT` | `0.0` | Required PR-AUC improvement over champion |
| `FAILURE_THRESHOLD` | model metadata / `0.5` | API binary risk threshold |
| `API_ADMIN_TOKEN` | unset | Protect drift update/report upload endpoints |
| `API_URL` | Jenkins-specific | Backend URL used by the drift publisher |
| `PUSHGATEWAY_URL` | Jenkins-specific | Pushgateway URL for CI/scenario metrics |
