# Cost Estimation — AI381 Diabetes ML Service

## Local / Academic Setup (minikube)
- minikube on local machine: $0.00 / month
- GitHub Actions & GHCR (public repo): $0.00 / month
- Local SQLite MLflow tracking: $0.00 / month
- **Total Current Cost:** **$0.00 / month**

## Indicative estimate (verify with provider pricing calculator)
- Managed Kubernetes control plane: $0.00 - $73.00 / month
- 1 small worker VM (2 vCPU, 2 GB RAM): ~$15.00 - $25.00 / month
- Container image & model artifact storage: ~$0.50 - $2.00 / month
- Managed PostgreSQL for MLflow: ~$12.00 - $18.00 / month
- Load balancer & light inference traffic: ~$16.00 - $20.00 / month
- LLM API usage: TBD (once Part 2 exists)
- **Estimated Total:** **~$44.00 - $138.00 / month**
