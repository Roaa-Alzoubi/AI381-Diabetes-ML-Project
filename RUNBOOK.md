# Operations Runbook — Diabetes Prediction Service

## Overview
- Service: `diabetes-api` on port `8000`
- Health check: `GET /health`
- Prediction endpoint: `POST /predict`
- Manifests: `k8s/deployment.yaml`, `k8s/service.yaml`

## Deploy on minikube
1. `minikube start`
2. `kubectl apply -f k8s/`
3. `kubectl get pods,svc -l app=diabetes-api`

## Verify Endpoints
Run port-forward:
`kubectl port-forward svc/diabetes-api 8000:8000`
Test health and prediction:
`curl -s http://127.0.0.1:8000/health`

## Self-Healing Check
`kubectl delete pod -l app=diabetes-api`
`kubectl get pods -l app=diabetes-api -w`

## Rollback
- Cluster rollback: `kubectl rollout undo deployment/diabetes-api`
- GitOps rollback: revert commit in `k8s/deployment.yaml`, push to `main`, and run `kubectl apply -f k8s/`.
