# Architecture — AI381 Diabetes ML Service

## Diagram
data/diabetes.csv -> src/train.py -> MLflow -> src/promote.py (gate >= 0.005)
-> src/export.py -> models/diabetes_champion_portable.pkl
-> Git push to main -> GitHub Actions CI (tests, security scan, push image to GHCR)
-> GitOps commit updates k8s/deployment.yaml -> Argo CD syncs k8s/ -> minikube (FastAPI :8000)

## Main Components
- **ML & Promotion Gate (`src/`):** Trains models, logs runs to MLflow, enforces promotion gate, and exports the champion model.
- **FastAPI API (`src/api.py`):** Exposes `/health` and `/predict` on port `8000`.
- **CI/CD & GitOps (`.github/workflows/`, `Dockerfile`, `k8s/`):** Runs tests/security scan, builds/pushes the container image, updates Git manifests, and deploys to Kubernetes.
- **Kubernetes / minikube:** Runs `diabetes-api` Pod and Service with probes, resource limits, and self-healing.

## Visual Architecture Diagram

```mermaid
flowchart LR
    Data["Dataset (diabetes.csv)"] --> Train["Model Training & MLflow"]
    Train --> Gate{"Promotion Gate\n(min_gain >= 0.005)"}
    Gate -- Promoted --> Model["Champion Model (.pkl)"]
    Model --> API["FastAPI Service\n(/health, /predict)"]
    API --> Docker["Multi-Stage Docker Image"]
    Docker --> CI["GitHub Actions CI/CD\n(Test, Trivy Scan, GHCR, GitOps)"]
    CI --> Argo["Argo CD\n(GitOps sync)"] --> K8s["Kubernetes (minikube)\nDeployment +      Service + Probes"]
    API --> Metrics["/metrics + logs\n(monitoring)"]
```
