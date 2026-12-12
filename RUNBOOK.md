# Runbook — Diabetes ML API

## 1. Local & Kubernetes Startup

Run locally:
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Deploy to Kubernetes (minikube):
```bash
kubectl create namespace argocd
kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml
kubectl apply -f argocd/application.yaml
kubectl get application -n argocd          # expect Synced / Healthy
kubectl port-forward svc/diabetes-api 8000:8000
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

Use GitOps to roll back (do not use `kubectl rollout undo`, as Argo's `selfHeal` will undo manual commands). The `[skip ci]` tag stops CI from redeploying the bad code.
```bash
git revert --no-commit <bad-gitops-commit-sha>
git commit -m "revert: roll back deployment [skip ci]"
git push origin main
```

## 5. Monitoring

`/metrics` exposes request count, latency, and `diabetes_predictions_total`. Watch:
*   **5xx rate**
*   **p95 latency**
*   **Prediction drift:** "Diabetic" predictions drifting far from the training rate (~35%).
