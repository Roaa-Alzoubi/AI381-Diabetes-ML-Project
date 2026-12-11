# Runbook — Diabetes ML API

## 1. Local & Kubernetes Startup

Run locally:
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Deploy to Kubernetes (minikube):
```bash
kubectl apply -f k8s/
```

## 2. Rollout Verification

Check that the deployment rolled out cleanly and the pod is running:
```bash
kubectl rollout status deployment/diabetes-api
kubectl get pods -l app=diabetes-api
```

## 3. Sample Prediction Request (`curl`)

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Pregnancies": 2,
    "Glucose": 120,
    "BloodPressure": 70,
    "SkinThickness": 25,
    "Insulin": 80,
    "BMI": 28.5,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 35
  }'
```

## 4. Rollback & Troubleshooting

If a new deployment fails readiness/liveness probes or crashes:
```bash
kubectl rollout undo deployment/diabetes-api
kubectl logs -l app=diabetes-api
```
