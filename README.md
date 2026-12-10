
# AI381 Diabetes ML Project

## Project Overview
This project develops a production-oriented machine learning service for diabetes prediction using the Pima Indians Diabetes Dataset.

The project includes data preprocessing, model training, experiment tracking, model evaluation, and a model promotion gate using MLflow.

## Dataset
- **Dataset:** Pima Indians Diabetes Dataset
- **Target:** `Outcome`
- **Task:** Binary classification
- **Features:** 8 medical and demographic features

## Machine Learning Pipeline
The pipeline includes:
1. Replacing invalid zero values with missing values.
2. Handling missing values using median imputation.
3. Training and evaluating multiple machine learning models.
4. Tracking experiments and metrics using MLflow.
5. Selecting the best-performing model.

## Models Evaluated
- Logistic Regression
- Random Forest
- Gradient Boosting

## Model Evaluation Results

| Model               | Cross-validation F1 |
| Random Forest       | 0.6782              |
| Logistic Regression | 0.6545              |
| Gradient Boosting   | 0.6216              |

Random Forest was selected as the initial Champion model.

## MLflow and Model Promotion
MLflow is used to track experiments and manage the registered model.

The promotion gate compares the candidate model's cross-validation F1 score with the current Champion.

A candidate is promoted only when:

`candidate_f1 - champion_f1 >= 0.005`

Otherwise, the promotion is blocked, and the current Champion remains unchanged.

## Project Structure

```text
.
├── data/diabetes.csv              # Kaggle Pima dataset (committed so CI can train)
├── models/
│   └── diabetes_champion_portable.pkl   # exported champion (used by the API)
├── src/
│   ├── config.py                  # tracking URI, registry name, alias, MIN_GAIN
│   ├── data.py                    # loading + fixed 80/20 stratified split
│   ├── preprocessing.py           # replace_invalid_zeros (used INSIDE the pipeline)
│   ├── train.py                   # trains 3 models in one batch, logs to MLflow
│   ├── promotion_gate.py          # pure decision logic + MLflow comparison
│   ├── promote.py                 # runs the gate, updates the champion alias, exit codes
│   ├── export.py                  # champion -> models/diabetes_champion_portable.pkl
│   └── model_loader.py            # load_model() for the API
├── tests/                         # pytest (24 tests)
├── requirements.txt               # runtime (API / Docker)
├── requirements-dev.txt           # + mlflow, pytest
└── diabetes_experiments_corrected (3).ipynb   # exploration notebook
```

## How to run (from the repo root, Python 3.12)

```bash
pip install -r requirements-dev.txt
python -m pytest -v                                  # tests

python -m src.train                                  # prints batch_id=<uuid>
python -m src.promote --batch-id <uuid>              # the promotion gate
python -m src.export                                 # refresh models/*.pkl
mlflow ui --backend-store-uri sqlite:///mlflow.db    # browse runs
```

Try a different Random Forest (to see a PROMOTE decision):
`python -m src.train --rf-max-depth 6 --rf-min-samples-leaf 3`

### Gate exit codes
| Code | Meaning |
|---|---|
| 0 | PROMOTED (or first champion registered) |
| 3 | BLOCKED, the champion stays unchanged |
| other | error (e.g. missing metric, wrong tracking URI) |

The first batch always creates the first champion (the best CV F1 of that batch). Later batches
must beat the champion by at least `MIN_GAIN = 0.005` CV F1.

## For the API (FastAPI) developer
The model is a scikit-learn `Pipeline` that already contains the cleaning step, so just pass a
one-row `pandas.DataFrame` with these **8 columns, in any order but with exactly these names**:

`Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age`

```python
from src.model_loader import load_model
model = load_model()
model.predict(df)                 # 0 / 1
model.predict_proba(df)[:, 1]     # probability of diabetes
```
A value of 0 in Glucose, BloodPressure, SkinThickness, Insulin or BMI is treated as missing.

**Docker:** copy both `src/` and `models/` into the image. The pickle stores a reference to
`src.preprocessing.replace_invalid_zeros`, so it cannot be loaded without the `src` package.
Install `scikit-learn==1.6.1` exactly (other versions fail to load the pickle).

## Known limitations
- The MLflow store is a local SQLite file (`mlflow.db`); it is not shared between teammates.
  In production we would use an MLflow server with PostgreSQL and shared artifact storage.
- The gate compares one metric (CV F1) on one dataset split.

## Requirements

- `requirements.txt` — runtime only (API / Docker image).
- `requirements-dev.txt` — runtime **plus** `mlflow` and `pytest`, needed for training, the promotion gate and tests.

From a clean clone:

```bash
pip install -r requirements-dev.txt
```

## Notes
This repository is part of the AI381 Machine Learning Operations course project.

## Team
- Taimaa Faisal: ML training, MLflow tracking, promotion gate, tests
- Roa'a AL-Zoubi: Fast API service
- Hala Alkyam: Testing + docker
- Rawd Shatnawi: CI/CD
- Rawan Al-Theeb: Kubernetes + docs
  

## Prediction Service using FastAPI:
 
We added an API that lets you send patient data to the ML model and get a prediction back.

## Running the service
From the project folder, activate the virtual environment and run:

```bash
    source .venv/bin/activate
    python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```

To open the docs / try-it-out page:
http://127.0.0.1:8000/docs

Endpoints
Method / Path / Purpose
|---|---|---|
| GET | /health | Check that the service is up and the model file is available |
| POST | /predict | Predict diabetes from the eight features |

Example prediction payload
    {
      "Pregnancies": 2,
      "Glucose": 120,
      "BloodPressure": 70,
      "SkinThickness": 25,
      "Insulin": 80,
      "BMI": 28.5,
      "DiabetesPedigreeFunction": 0.5,
      "Age": 35
    }

The service returns the predicted class, its description, and the model's estimated diabetes probability.

Note: results are educational and informational only and are not a medical diagnosis.

## Quick Run & Deployment Docs

Run the FastAPI service with a single command:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```
