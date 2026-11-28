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

| Model | Cross-validation F1 |
|---|---:|
| Random Forest | 0.6782 |
| Logistic Regression | 0.6545 |
| Gradient Boosting | 0.6216 |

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
├── models/
│   ├── README.md
│   └── diabetes_champion_portable.pkl
├── src/
│   ├── __init__.py
│   ├── model_loader.py
│   ├── preprocessing.py
│   └── promotion_gate.py
├── requirements.txt
├── README.md
└── diabetes_experiments_corrected (1).ipynb
```

## Model Loading
The exported Champion model is stored in:

`models/diabetes_champion_portable.pkl`

The model can be loaded using the helper function in `src/model_loader.py`.

## Requirements
Install the project dependencies using:

```bash
pip install -r requirements.txt
```

## Notes
This repository is part of the AI381 Machine Learning Operations course project.
