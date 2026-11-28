import numpy as np
import pandas as pd

from src.data import FEATURES, load_data, split
from src.preprocessing import ZERO_AS_MISSING, replace_invalid_zeros
from src.train import build_models


def test_zeros_become_nan_only_in_listed_columns():
    df = pd.DataFrame([{c: 0 for c in FEATURES}])
    out = replace_invalid_zeros(df)
    assert out[ZERO_AS_MISSING].isna().all().all()
    assert out["Pregnancies"].iloc[0] == 0          # 0 is valid here
    assert df["Glucose"].iloc[0] == 0               # input not modified


def test_split_is_80_20_and_stratified(synthetic_csv):
    X, y = load_data(synthetic_csv)
    X_tr, X_te, y_tr, y_te = split(X, y)
    assert (len(X_tr), len(X_te)) == (240, 60)
    assert abs(y_tr.mean() - y_te.mean()) < 0.03


def test_all_pipelines_predict_when_values_are_zero(synthetic_csv):
    X, y = load_data(synthetic_csv)
    row = X.iloc[[0]].copy()
    row[ZERO_AS_MISSING] = 0
    for name, pipe in build_models(rf_n_estimators=10).items():
        proba = pipe.fit(X, y).predict_proba(row)
        assert not np.isnan(proba).any(), name
