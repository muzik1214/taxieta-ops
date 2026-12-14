"""Model-agnostic evaluation: the same metrics for baseline, TF model and champion."""

from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    abs_err = np.abs(err)
    return {
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "median_ae": float(np.median(abs_err)),
        "p90_ae": float(np.quantile(abs_err, 0.9)),
        "mape": float((abs_err / np.maximum(y_true, 1.0)).mean()),
        "bias": float(err.mean()),
    }


def segment_metrics(
    features: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, by: str = "pu_borough"
) -> pd.DataFrame:
    """MAE per segment: catches a model that is good on average but bad for airports or Staten Island."""
    frame = pd.DataFrame({by: features[by].to_numpy(), "abs_err": np.abs(np.asarray(y_pred) - np.asarray(y_true))})
    return frame.groupby(by)["abs_err"].agg(mae="mean", n="size").sort_values("n", ascending=False).reset_index()
