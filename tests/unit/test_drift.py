import numpy as np
import pandas as pd

from taxieta.monitoring.drift import categorical_psi, compute_drift, psi


def test_psi_zero_for_identical_distributions():
    x = np.random.default_rng(0).normal(size=20_000)
    assert psi(x, x) < 1e-3


def test_psi_detects_mean_shift():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=20_000), rng.normal(1.0, 1, 20_000)) > 0.25


def test_psi_handles_constant_feature():
    assert psi(np.zeros(100), np.zeros(100)) < 1e-3


def test_categorical_psi_new_category():
    ref = pd.Series(["a"] * 90 + ["b"] * 10)
    cur = pd.Series(["a"] * 50 + ["c"] * 50)
    assert categorical_psi(ref, cur) > 0.25


def test_compute_drift_flags_major_shift():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"x": rng.normal(size=5000), "c": rng.choice(["a", "b"], 5000)})
    cur = pd.DataFrame({"x": rng.normal(2, 1, 5000), "c": rng.choice(["a", "b"], 5000)})
    res = compute_drift(ref, cur, ["x"], ["c"])
    assert res.retrain_recommended
    assert res.psi["x"] > 0.25 and res.psi["c"] < 0.1
