# AI381 Diabetes ML Project

An end-to-end machine learning and MLOps service for diabetes prediction built on the Pima Indians Diabetes Dataset, covering preprocessing, MLflow tracking, promotion gating, FastAPI inference, containerization, CI/CD, and Kubernetes deployment.

## Dataset & Problem Overview
- **Dataset:** Pima Indians Diabetes Dataset
- **Task:** Binary classification (`Outcome`) using 8 clinical and demographic features (`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`)
- **Data Cleaning:** Invalid zero values in clinical features (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) are treated as missing and handled inside the preprocessing/training pipeline.

## ML Pipeline & Promotion Gate
- **Models Evaluated:** Logistic Regression, Random Forest, and Gradient Boosting (`src/train.py`), using cross-validation on the training split and logging runs to MLflow.
- **Promotion Gate (`src/promotion_gate.py` & `src/promote.py`):** Compares candidate CV F1 against the current Champion (`MIN_GAIN = 0.005`).
  - Exit code `0`: Promoted (or initial Champion registered)
  - Exit code `3`: Blocked (Champion unchanged)
  - Other exit codes: Execution/validation error

## Project Structure
```text
.
├── .github/workflows/             # CI/CD & GitOps workflow
├── data/diabetes.csv              # Dataset used for training and CI
├── k8s/                           # Kubernetes manifests (Deployment, Service)
├── models/                        # Exported champion model (.pkl)
├── src/                           # Training, MLflow gate, export, and FastAPI app
├── tests/                         # Unit and integration tests (pytest)
├── ARCHITECTURE.md                # System architecture & Mermaid diagram
├── RUNBOOK.md                     # Operations, rollout verification, and rollback
├── COST.md                        # Infrastructure cost analysis
├── Dockerfile                     # Multi-stage container build
├── requirements.txt               # Runtime dependencies
└── requirements-dev.txt           # Development & training dependencies
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements-dev.txt
```

### 2. Run API Locally (Single Command)
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

### 3. Training, Promotion Gate & Tests
```bash
python -m pytest -v
python -m src.train
python -m src.promote --batch-id <uuid>
python -m src.export
```

### 4. Kubernetes Deployment (minikube)
```bash
kubectl create namespace argocd
kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml
kubectl apply -f argocd/application.yaml
kubectl get application -n argocd          # expect Synced / Healthy
kubectl port-forward svc/diabetes-api 8000:8000
```

## API Endpoints
- `GET /health` — Service and model readiness status
- `POST /predict` — Predict diabetes class and probability from the 8 input features

## Project Documentation
- `ARCHITECTURE.md` — System components, data/deployment flow, and Mermaid diagram
- `RUNBOOK.md` — Startup, rollout status check, sample `curl` request, and rollback steps
- `COST.md` — Local vs. cloud resource and cost considerations

## Known Limitations
- MLflow tracking currently uses a local SQLite backend (`mlflow.db`) rather than a shared centralized server.
- Model promotion evaluates a single metric (`CV F1`) on the dataset split and is run manually rather than automatically inside CI.
- Gate threshold (0.005) is smaller than CV F1 std, so small gains may be noise.
- The committed model is exported manually; CI validates the pipeline but does not overwrite models/.

## Team
- **Taimaa Faisal:** Model training, MLflow tracking, promotion gate, and gate tests
- **Ruaa:** FastAPI service, Pydantic validation, and API tests
- **Hala:** Testing suite, `Dockerfile` multi-stage build, and `.dockerignore`
- **Rawd:** CI/CD and GitOps pipeline (`.github/workflows/`)
- **Rawan Altheeb:** Kubernetes manifests (`k8s/`), `ARCHITECTURE.md`, `RUNBOOK.md`, and `COST.md`
