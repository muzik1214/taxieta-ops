"""Full loop on synthetic data: train -> register -> load by alias -> predict -> compare."""

import mlflow
import pytest

from taxieta.config import get_settings
from taxieta.data.clean import clean_trips
from taxieta.data.synthetic import make_trips
from taxieta.models.train import run_training
from taxieta.registry import compare_on_frame, get_alias_version, promote, rollback


@pytest.mark.slow
def test_train_register_serve_compare():
    out = run_training(synthetic=True, epochs=2, register=True)
    assert out["tensorflow"]["mae"] > 0
    assert get_alias_version("champion") == "1"

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    model = mlflow.pyfunc.load_model("models:/taxieta-duration@champion")
    frame, _ = clean_trips(make_trips(2_000, "2025-01", seed=11), "2025-01")
    preds = model.predict(frame.drop(columns=["duration_min"]))
    assert len(preds) == len(frame) and (preds > 0).all()

    out2 = run_training(synthetic=True, epochs=1, register=True)
    assert out2.get("model_version") in {"2", None}
    cmp_ = compare_on_frame(frame)
    assert "champion" in cmp_ and "recommend_promotion" in cmp_

    if out2.get("model_version") == "2":
        promote("2")
        assert get_alias_version("champion") == "2"
        assert rollback() == "1"
