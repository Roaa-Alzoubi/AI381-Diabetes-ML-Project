"""Train the 3 candidate models in ONE batch and log everything to MLflow.

Usage:
    python -m src.train
    python -m src.train --rf-max-depth 6 --rf-min-samples-leaf 3     # try a different RF
Prints  batch_id=<uuid>  which is passed to  python -m src.promote --batch-id <uuid>
"""
import argparse
import uuid

import mlflow
import mlflow.sklearn
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config
from src.data import load_data, split
from src.preprocessing import replace_invalid_zeros


def make_pipeline(classifier, scale: bool = False) -> Pipeline:
    zero_handler = FunctionTransformer(
        replace_invalid_zeros, validate=False, feature_names_out="one-to-one"
    )
    steps = [("zero_handler", zero_handler), ("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def build_models(rf_n_estimators=300, rf_max_depth=10, rf_min_samples_leaf=2) -> dict:
    return {
        "Logistic-Regression": make_pipeline(
            LogisticRegression(max_iter=1000, random_state=config.SEED), scale=True),
        "Random-Forest": make_pipeline(
            RandomForestClassifier(
                n_estimators=rf_n_estimators, max_depth=rf_max_depth,
                min_samples_split=5, min_samples_leaf=rf_min_samples_leaf,
                class_weight="balanced", random_state=config.SEED)),
        "Gradient-Boosting": make_pipeline(
            GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.05, max_depth=3,
                random_state=config.SEED)),
    }


SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc"}


def train_batch(models: dict | None = None, n_jobs: int = 1) -> tuple[str, list[dict]]:
    """Train + log every model in its own run. Returns (batch_id, results)."""
    models = models or build_models()
    X, y = load_data()
    X_train, X_test, y_train, y_test = split(X, y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    batch_id = str(uuid.uuid4())

    mlflow.set_experiment(config.EXPERIMENT_NAME)
    results = []
    for run_name, model in models.items():
        with mlflow.start_run(run_name=run_name) as run:
            # CV on the training split only (the test split is never used for selection)
            cv_scores = cross_validate(clone(model), X_train, y_train, cv=cv,
                                       scoring=SCORING, n_jobs=n_jobs)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

            metrics = {
                "test_accuracy": accuracy_score(y_test, y_pred),
                "test_precision": precision_score(y_test, y_pred, zero_division=0),
                "test_recall": recall_score(y_test, y_pred, zero_division=0),
                "test_f1": f1_score(y_test, y_pred, zero_division=0),
                "test_roc_auc": roc_auc_score(y_test, y_prob),
                "cv_accuracy_mean": cv_scores["test_accuracy"].mean(),
                "cv_f1_mean": cv_scores["test_f1"].mean(),
                "cv_f1_std": cv_scores["test_f1"].std(),
                "cv_auc_mean": cv_scores["test_roc_auc"].mean(),
            }
            mlflow.log_params(model.named_steps["classifier"].get_params())
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            mlflow.set_tag("training_batch_id", batch_id)
            mlflow.set_tag("model_name", run_name)

            # cloudpickle: the pipeline references src.preprocessing.replace_invalid_zeros
            info = mlflow.sklearn.log_model(
                model, name="model", serialization_format="cloudpickle")
            # remembered so the gate can register THIS model later if it wins
            mlflow.set_tag("model_uri", info.model_uri)

            results.append({"model": run_name, "run_id": run.info.run_id, **metrics})
            print(f"{run_name:22s} cv_f1={metrics['cv_f1_mean']:.4f} "
                  f"test_f1={metrics['test_f1']:.4f}")
    return batch_id, results


if __name__ == "__main__":
    mlflow.set_tracking_uri(config.TRACKING_URI)
    p = argparse.ArgumentParser()
    p.add_argument("--rf-n-estimators", type=int, default=300)
    p.add_argument("--rf-max-depth", type=int, default=10)
    p.add_argument("--rf-min-samples-leaf", type=int, default=2)
    a = p.parse_args()
    bid, _ = train_batch(build_models(a.rf_n_estimators, a.rf_max_depth, a.rf_min_samples_leaf))
    print(f"batch_id={bid}")
