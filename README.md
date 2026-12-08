# Industrial Predictive Maintenance — End-to-End MLOps Pipeline

An end-to-end MLOps platform for predicting industrial machine failures using the **AI4I 2020 Predictive Maintenance** dataset. This project automates exploratory data analysis, strict schema validation, stratified preprocessing, MLflow experiment tracking, Champion/Challenger model promotion, Docker containerization, Jenkins CI/CD orchestration, and local Kubernetes deployment on Docker Desktop.

---

## Architecture & Local Deployment Stack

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

## Step 1: Exploratory Data Analysis (EDA)

The reference dataset (`maintenance_ref.csv`) contains **10,000 rows** and **14 columns**, with 6 core sensor/machine input features (`Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`) and the binary target `Machine failure`.

* **Data Quality:** `0` missing values and `0` duplicate rows.
* **Class Imbalance:** `9,661` normal operations (`96.61%`) vs. `339` failures (`3.390%`).
* **Key Signals:** Failure density shifts strongly toward higher `Torque [Nm]` values; `Air temperature [K]` and `Process temperature [K]` correlate at `0.88`, while `Rotational speed [rpm]` and `Torque [Nm]` correlate at `-0.88`.

### Dataset Loading & Schema Check
![Dataset Overview](docs/screenshots/1.png)
![Schema Validation](docs/screenshots/2.png)

### Summary Statistics & Class Imbalance
![Summary Statistics](docs/screenshots/3.png)

### Failure Distributions & Sensor Correlations
![Failure Distributions](docs/screenshots/4.png)
![Sensor Correlations](docs/screenshots/5.png)

---

## Step 2: Data Validation & Stratified Preprocessing

Before model training, strict validation checks verify all required columns, non-null values, binary target values (`{0, 1}`), and valid machine types (`{L, M, H}`). The dataset is then split using stratified sampling to preserve the `3.39%` failure rate across all splits and saved to `artifacts/preprocessing/preprocessed_data.pkl`:

* **Train:** `7,000` rows (`237` failures)
* **Validation:** `1,500` rows (`51` failures)
* **Test:** `1,500` rows (`51` failures)

![Data Validation](docs/screenshots/11.png)
![Stratified Split](docs/screenshots/22.png)

---

## Step 3: Experiment Tracking & Model Selection (MLflow)

MLflow is initialized with a local SQLite tracking backend (`mlflow.db`) under the `machine_failure_detection` experiment. Four candidate classifiers are trained, evaluated, and ranked by **Validation PR-AUC** to handle class imbalance:

| Model | Val PR-AUC | Val ROC-AUC | Val Recall | Test PR-AUC | Test ROC-AUC | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Champion)** | **0.7610** | **0.9839** | 0.7255 | **0.8287** | 0.9688 | 3.06 |
| **RandomForest** | 0.6654 | 0.9680 | 0.5098 | 0.7456 | 0.9699 | 1.96 |
| **XGBoost** | 0.6602 | 0.9800 | 0.8627 | 0.7629 | 0.9697 | 0.98 |
| **LogisticRegression** | 0.3829 | 0.8750 | 0.7255 | 0.3856 | 0.9034 | 0.07 |

**LightGBM** is selected as the initial challenger and registered as `models:/Machine_Failure_Detection@champion`.

![MLflow SQLite Initialization](docs/screenshots/111.png)
![LightGBM and XGBoost Training Logs](docs/screenshots/222.png)
![Model Comparison Table](docs/screenshots/333.png)
![Champion Challenger Selection](docs/screenshots/444.png)

---

## Step 4: Model Export & Docker Compose Verification

The champion model is exported from the MLflow registry to `artifacts/mlflow/Machine_Failure_Detection/1.0.0/model.pkl` so it can be packaged directly into the FastAPI backend image. Both the API and frontend services are then built and verified locally with Docker Compose.

```powershell
# Export champion model from MLflow registry
python -c "import pickle, mlflow.sklearn; from pathlib import Path; mlflow.set_tracking_uri('sqlite:///mlflow.db'); m = mlflow.sklearn.load_model('models:/Machine_Failure_Detection@champion'); p = Path('artifacts/mlflow/Machine_Failure_Detection/1.0.0/model.pkl'); p.parent.mkdir(parents=True, exist_ok=True); pickle.dump(m, p.open('wb')); print('Saved:', p)"

# Build and start services locally
docker compose up -d --build
```

![Export Champion Model](docs/screenshots/Model_Pulling.png)
![Docker Image Build](docs/screenshots/buildDocker.png)
![Docker Compose Port Check](docs/screenshots/3333.png)
![Docker Compose Up Healthy](docs/screenshots/4444.png)

---

## Step 5: CI/CD Automation with Jenkins

A custom Jenkins Docker image (`mlops-jenkins`) is built with Python 3.11, `kubectl`, Deepchecks, and MLflow dependencies to orchestrate two automated pipelines:

1. **`ml-pipeline`**: Runs data validation, drift detection, model retraining, and Champion/Challenger promotion checks (`Finished: SUCCESS`).
2. **`deploy-pipeline`**: Exports the champion model, builds versioned Docker images (`maintenance-backend:6-34fbfc3` and `maintenance-frontend:6-34fbfc3`), and performs a rolling Kubernetes deployment (`Finished: SUCCESS`).

```powershell
docker build -t mlops-jenkins -f jenkins\Dockerfile .
```

![Jenkins Docker Image Build](docs/screenshots/1.1.png)
![Jenkins Plugin Setup](docs/screenshots/2.2.png)
![Jenkins ML Pipeline Initial Run](docs/screenshots/3.3.png)
![ML Pipeline Success](docs/screenshots/SUCESS%20ML_PIPELINE.png)
![Deploy Pipeline Success](docs/screenshots/SUCESS_DEPLOY.png)

---

## Step 6: Local Kubernetes Deployment (`docker-desktop`)

The application is deployed to Docker Desktop's local Kubernetes cluster inside the `predictive-maintenance` namespace using `imagePullPolicy: IfNotPresent` for locally built images.

```powershell
# Switch context and apply manifests
kubectl config use-context docker-desktop
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/backend/
kubectl apply -f k8s/frontend/

# Verify pods and services
kubectl get pods,svc -n predictive-maintenance

# Port-forward the frontend service
kubectl port-forward -n predictive-maintenance svc/maintenance-frontend-service 3001:3000
```

![Docker Desktop Kubernetes Running](docs/screenshots/2.1.png)
![Applying Kubernetes Manifests](docs/screenshots/3.1.png)
![Pods Running](docs/screenshots/4.1.png)
![Port Forwarding Frontend](docs/screenshots/5.1.png)

---

## Step 7: Live Inference, Web UI & Operations Monitor

### FastAPI Endpoint Verification (`http://localhost:30080`)
Verify health, model metadata, and live `/predict` inference directly from PowerShell:

```powershell
# Health check
curl.exe -s http://localhost:30080/health

# High-stress failure prediction test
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

**Expected High-Risk Response:**
```json
{
  "results": [
    {
      "predicted_failure": 1,
      "failure_probability": 0.996525,
      "risk_status": "high"
    }
  ],
  "threshold": 0.8314087640828889,
  "count": 1
}
```

![High-Risk API Prediction Verification](docs/screenshots/4.4.png)

### Web Application (`http://localhost:3001`)
The Next.js frontend provides single-machine failure risk assessment, batch CSV scoring, and a real-time Operations Monitor displaying model readiness (`CHAMPION READY`), drift status (`Drift stable · 0.0%`), and P95 inference latency (`48 ms`).

![Landing Page](docs/screenshots/11111.jpg)
![Sensor Input Form](docs/screenshots/22222.jpg)
![Normal Operating Prediction](docs/screenshots/33333.jpg)
![High Risk Failure Alert](docs/screenshots/44444.jpg)
![Operations Monitor](docs/screenshots/Monitoring_5.jpg)

---

## Push to GitHub

```powershell
git add README.md docs/screenshots/
git commit -m "docs: update README with full MLOps walkthrough and screenshots"
git push origin main
```