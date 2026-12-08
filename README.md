# Industrial Predictive Maintenance â€” End-to-End MLOps Pipeline

An end-to-end MLOps platform for **AI4I 2020** machine-failure detection. It retains the full operating stack: **DVC/DagsHub, MLflow, Jenkins, FastAPI, Next.js, Docker, Kubernetes, Prometheus, Pushgateway, Evidently, Deepchecks, and Alertmanager-to-Slack**.

The model uses six inputs: `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, and `Tool wear [min]`. The binary target is `Machine failure` (`0` = normal, `1` = failure).

---

## Architecture and Workflows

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

### Data and Model Pipeline
1. **DVC** restores both the reference population and the current labeled batch.
2. **Deepchecks** schema/value validation and data-integrity suites act as blocking gates.
3. **Evidently** compares the six sensor-feature distributions. A drift share **greater than 30%** triggers continuous training.
4. **Jenkins** trains LightGBM, XGBoost, Random Forest, and Logistic Regression candidates and logs validation/test metrics and sklearn pipelines to the `machine_failure_detection` MLflow experiment.
5. The top validation PR-AUC challenger is compared with the current MLflow `champion`. Before changing the alias, the candidate must detect at least **9 of 11** held-out machine failures.
6. Jenkins publishes drift metrics to `/update-drift-metrics` and CI/scenario outcomes to Prometheus Pushgateway.

### Deployment and Serving
The deploy pipeline resolves `models:/Machine_Failure_Detection@champion` from MLflow Registry, stages that exact registry model for the image build, and builds backend/frontend images tagged with `<build-number>-<commit-sha>`. It deploys with `kubectl set image`; failed rollouts call `kubectl rollout undo`. Kubernetes resources live in namespace `predictive-maintenance`.

FastAPI serves `/predict`, `/predictCSV`, `/metrics`, `/metrics-summary`, `/drift-status`, `/drift-report`, and the protected `/update-drift-metrics` endpoint. Prometheus scrapes `/metrics`; Alertmanager routes maintenance alerts to Slack.

---

## Local Deployment Stack (`docker-desktop`)

| Component | Where It Runs | Access / Endpoint |
| :--- | :--- | :--- |
| **Jenkins** | Docker container (`jenkins_mlops`) on Docker Desktop (repo mounted at `/workspace`) | `http://localhost:8080` |
| **Kubernetes** | Local single-node cluster (`docker-desktop`, `v1.36.1`) | `https://kubernetes.docker.internal:6443` |
| **Backend API (FastAPI)** | Pod `maintenance-backend` in namespace `predictive-maintenance` | `http://localhost:30080` (`NodePort`) |
| **Frontend UI (Next.js)** | Pod `maintenance-frontend` in namespace `predictive-maintenance` | `http://localhost:3001` (via `kubectl port-forward`) |
| **MLflow Registry** | Local SQLite backend (`mlflow.db`) + artifact store | `models:/Machine_Failure_Detection@champion` |

![Local Deployment Architecture](docs/screenshots/DEPLOYMENT.png)
![End-to-End Working Summary](docs/screenshots/WORKING.png)

---

## Repository Layout

```text
.dvc/                 DVC configuration
backend/              FastAPI service and Dockerfile
frontend/             Next.js dashboard and Dockerfile
jenkins/              ML/deploy pipelines and automation scripts
k8s/                  application, namespace, ingress, monitoring, and alert manifests
notebooks/            EDA, preprocessing, model training, and MLflow registry
test/                 API, promotion, validation, and scenario-gate tests
testing/              Deepchecks suite and isolated dependencies
docs/screenshots/     Visual walkthrough screenshots
docker-compose.yml    local API + frontend stack
.env.example          environment-variable template
requirements.txt      Python training/API dependencies
```

---

## Step-by-Step Visual Walkthrough

### Step 1: Exploratory Data Analysis (EDA)
The reference dataset (`maintenance_ref.csv`) contains **10,000 rows** and **14 columns**, with `0` missing values and `0` duplicate rows. The target `Machine failure` is heavily imbalanced (`9,661` normal operations vs. `339` failures, `3.390%`). Failure density shifts strongly toward higher `Torque [Nm]` values.

![Dataset Overview](docs/screenshots/1.png)
![Schema Validation](docs/screenshots/2.png)
![Summary Statistics](docs/screenshots/3.png)
![Failure Distributions](docs/screenshots/4.png)
![Sensor Correlations](docs/screenshots/5.png)

---

### Step 2: Data Validation & Stratified Preprocessing
Strict validation checks verify required columns, non-null values, binary target values (`{0, 1}`), and valid machine types (`{L, M, H}`). The dataset is split using stratified sampling and saved to `artifacts/preprocessing/preprocessed_data.pkl`:

* **Train:** `7,000` rows (`237` failures)
* **Validation:** `1,500` rows (`51` failures)
* **Test:** `1,500` rows (`51` failures)

![Data Validation](docs/screenshots/11.png)
![Stratified Split](docs/screenshots/22.png)

---

### Step 3: Experiment Tracking & Model Selection (MLflow)
Four candidate classifiers are trained and logged to MLflow under the `machine_failure_detection` experiment, ranked by **Validation PR-AUC**:

| Model | Val PR-AUC | Val ROC-AUC | Val Recall | Test PR-AUC | Test ROC-AUC | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Champion)** | **0.7610** | **0.9839** | 0.7255 | **0.8287** | 0.9688 | 3.06 |
| **RandomForest** | 0.6654 | 0.9680 | 0.5098 | 0.7456 | 0.9699 | 1.96 |
| **XGBoost** | 0.6602 | 0.9800 | 0.8627 | 0.7629 | 0.9697 | 0.98 |
| **LogisticRegression** | 0.3829 | 0.8750 | 0.7255 | 0.3856 | 0.9034 | 0.07 |

**LightGBM** is selected and registered as `models:/Machine_Failure_Detection@champion`.

![MLflow SQLite Initialization](docs/screenshots/111.png)
![Model Training Logs](docs/screenshots/222.png)
![Model Comparison Table](docs/screenshots/333.png)
![Champion Challenger Selection](docs/screenshots/444.png)

---

### Step 4: Model Export & Docker Compose Verification
Export the champion model from MLflow Registry and verify the local API + Frontend containers with Docker Compose:

```powershell
python jenkins/register_best_model.py --export-champion
docker compose up -d --build
```

![Model Export](docs/screenshots/Model_Pulling.png)
![Docker Image Build](docs/screenshots/buildDocker.png)
![Docker Compose Port Check](docs/screenshots/3333.png)
![Docker Compose Up](docs/screenshots/4444.png)

---

### Step 5: CI/CD Automation with Jenkins
Build the custom Jenkins image (`jenkins/Dockerfile`) with Python 3.11, `kubectl`, Deepchecks, and MLflow, then run `ml-pipeline` and `deploy-pipeline`:

```powershell
docker build -t mlops-jenkins -f jenkins\Dockerfile .
```

![Jenkins Docker Image Build](docs/screenshots/1.1.png)
![Jenkins Plugin Setup](docs/screenshots/2.2.png)
![Jenkins Initial Pipeline](docs/screenshots/3.3.png)
![ML Pipeline Success](docs/screenshots/SUCESS%20ML_PIPELINE.png)
![Deploy Pipeline Success](docs/screenshots/SUCESS_DEPLOY.png)

---

### Step 6: Local Kubernetes Deployment (`docker-desktop`)
Deploy the manifests to the `predictive-maintenance` namespace and port-forward the frontend service:

```powershell
kubectl config use-context docker-desktop
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/backend/
kubectl apply -f k8s/frontend/
kubectl get pods,svc -n predictive-maintenance
kubectl port-forward -n predictive-maintenance svc/maintenance-frontend-service 3001:3000
```

![Docker Desktop Kubernetes Running](docs/screenshots/2.1.png)
![Applying Kubernetes Manifests](docs/screenshots/3.1.png)
![Pods Running](docs/screenshots/4.1.png)
![Port Forwarding Frontend](docs/screenshots/5.1.png)

---

### Step 7: Live Inference, Web UI & Operations Monitor Tests

#### FastAPI Endpoint Verification (`http://localhost:30080`)
```powershell
curl.exe -s http://localhost:30080/health

@'
{
  "Type": "L",
  "Air temperature [K]": 298.8,
  "Process temperature [K]": 308.9,
  "Rotational speed [rpm]": 1450,
  "Torque [Nm]": 65.5,
  "Tool wear [min]": 220
}
'@ | curl.exe -s -X POST http://localhost:30080/predict -H "Content-Type: application/json" -d "@-"
```

![High-Risk API Prediction Result](docs/screenshots/4.4.png)

#### Web Application & Live UI Tests (`http://localhost:3001`)
The Next.js dashboard provides single-machine risk assessment, batch CSV scoring, and a live Operations Monitor showing model readiness (`CHAMPION READY`), drift status (`Drift stable Â· 0.0%`), and P95 latency (`48 ms`).

* **Landing Page (`/`):**
  ![Landing Page](docs/screenshots/11111.png)

* **Sensor Input Form (`/predict`):**
  ![Sensor Input Form](docs/screenshots/22222.png)

* **Normal Operation Test (`Type: M`, `Torque: 40 Nm`, `Tool wear: 100 min` -> `0.0%` Normal Risk):**
  ![Normal Operating Prediction](docs/screenshots/33333.png)

* **High-Stress Failure Test (`Type: L`, `Torque: 68 Nm`, `Tool wear: 220 min` -> `99.8%` High Risk):**
  ![High Risk Failure Alert](docs/screenshots/44444.png)

* **Operations Monitor (`/live` â€” `CHAMPION READY`, `Drift stable Â· 0.0%`, `48 ms` P95 Latency):**
  ![Operations Monitor](docs/screenshots/Monitoring_5.png)

---

## Dataset Setup, Tests & Configuration

### Dataset & DVC
1. Place the **AI4I 2020** dataset at `data/raws/maintenance_ref.csv`.
2. Generate a simulated incoming batch for drift testing: `python jenkins/simulate_new_data.py`.
3. Track datasets with DVC:
   ```bash
   dvc add data/raws/maintenance_ref.csv data/raws/new_data.csv
   dvc push
   ```

### Tests and Operational Checks
```bash
pytest -q test/
python test/test_maintenance_scenario.py
python jenkins/validate_data.py
python jenkins/drift_detection.py
```

### Environment Variables

| Variable | Default | Purpose |
| :--- | :---: | :--- |
| `MLFLOW_EXPERIMENT_NAME` | `machine_failure_detection` | MLflow experiment name |
| `MLFLOW_REGISTERED_MODEL` | `Machine_Failure_Detection` | Registered model name |
| `DRIFT_THRESHOLD` | `0.3` | Retrain when drift share exceeds this value |
| `MIN_DETECTED` | `9` | Minimum held-out failures detected out of 11 |
| `MIN_IMPROVEMENT` | `0.0` | Required PR-AUC improvement over champion |
| `FAILURE_THRESHOLD` | model metadata / `0.5` | API binary risk threshold |
| `API_ADMIN_TOKEN` | unset | Protects drift update/report upload endpoints |
| `API_URL` | Jenkins-specific | Backend URL used by the drift publisher |
| `PUSHGATEWAY_URL` | Jenkins-specific | Pushgateway URL for CI/scenario metrics |
