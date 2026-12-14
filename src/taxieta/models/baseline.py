"""LightGBM baseline on the same features.

Every TF run is compared against this. If the deep model cannot beat a
gradient-boosted tree on tabular data, it does not get registered.
"""

from __future__ import annotations

from collections.abc import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd


def _prep(df: pd.DataFrame, categorical: Sequence[str], numeric: Sequence[str]) -> pd.DataFrame:
    x = df[[*categorical, *numeric]].copy()
    for c in categorical:
        x[c] = x[c].astype("category")
    return x


def train_baseline(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    categorical: Sequence[str],
    numeric: Sequence[str],
    target: str,
    seed: int = 42,
) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        objective="regression",  # L2 on the log target (measured better than L1 here; OPTIMIZATION.md section 3)
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=127,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        verbose=-1,
    )
    xt, xv = _prep(train, categorical, numeric), _prep(valid, categorical, numeric)
    # Align category levels so unseen zones in valid do not shift codes.
    for c in categorical:
        xv[c] = pd.Categorical(xv[c], categories=xt[c].cat.categories)
    model.fit(
        xt,
        np.log(train[target]),
        eval_set=[(xv, np.log(valid[target]))],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    model.categories_ = {c: xt[c].cat.categories for c in categorical}
    return model


def predict_baseline(
    model: lgb.LGBMRegressor, df: pd.DataFrame, categorical: Sequence[str], numeric: Sequence[str]
) -> np.ndarray:
    x = _prep(df, categorical, numeric)
    for c in categorical:
        x[c] = pd.Categorical(x[c], categories=model.categories_[c])
    return np.exp(np.asarray(model.predict(x)))
