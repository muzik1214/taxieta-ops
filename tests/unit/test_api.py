import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from taxieta.config import load_params
from taxieta.features import FeatureBuilder
from taxieta.models.data import split_xy
from taxieta.models.model import build_model
from taxieta.models.packaging import export_saved_model

P = load_params()
CAT, NUM = P["features"]["categorical"], P["features"]["numeric"]


@pytest.fixture
def client(tmp_path, monkeypatch, clean_frame, zones):
    """Build a tiny untrained model in the exact on-disk layout the init container produces."""
    fb = FeatureBuilder(zones).fit(clean_frame)
    x = fb.transform(clean_frame)
    vocab = {c: sorted(x[c].astype(str).unique()) for c in CAT}
    xn, _ = split_xy(x, CAT, NUM, None)
    model = build_model(vocab, NUM, xn, P["model"]["embedding_dims"], hidden_units=16, residual_blocks=1)
    export_saved_model(model, tmp_path / "tfserving" / "taxieta" / "1", CAT, NUM)
    fb.save(tmp_path / "features.json")
    (tmp_path / "feature_spec.json").write_text(json.dumps({"categorical": CAT, "numeric": NUM}))
    (tmp_path / "model.json").write_text(
        json.dumps({"model_name": "taxieta-duration", "alias": "champion", "version": "1", "run_id": "test"})
    )
    monkeypatch.setenv("TAXIETA_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("TAXIETA_SERVING_BACKEND", "local")
    from taxieta.serving.app import app

    with TestClient(app) as c:
        yield c


TRIP = {
    "pickup_datetime": "2024-01-15T08:30:00",
    "pu_location_id": 132,
    "do_location_id": 161,
    "trip_distance": 17.2,
    "passenger_count": 1,
}


def test_predict_ok(client):
    r = client.post("/predict", json={"trips": [TRIP, {**TRIP, "trip_distance": 1.1}]})
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "1"
    assert len(body["predictions"]) == 2
    assert all(1 <= p["duration_min"] <= 240 for p in body["predictions"])


@pytest.mark.parametrize(
    "bad",
    [
        {**TRIP, "pu_location_id": 999},
        {**TRIP, "trip_distance": -1},
        {**TRIP, "passenger_count": 12},
        {**TRIP, "pickup_datetime": "not-a-date"},
    ],
)
def test_invalid_input_rejected(client, bad):
    assert client.post("/predict", json={"trips": [bad]}).status_code == 422


def test_batch_limit(client):
    assert client.post("/predict", json={"trips": [TRIP] * 1001}).status_code == 422


def test_metrics_and_info(client):
    client.post("/predict", json={"trips": [TRIP]})
    assert "taxieta_trips_scored_total" in client.get("/metrics").text
    assert client.get("/model-info").json()["backend"] == "local"
    assert client.get("/ready").json()["status"] == "ready"


def test_predictions_are_logged(client, tmp_path):
    from taxieta.config import get_settings

    client.post("/predict", json={"trips": [TRIP]})
    logs = list(get_settings().prediction_log_dir.rglob("*.jsonl"))
    assert logs
    rec = json.loads(logs[0].read_text().splitlines()[-1])
    assert rec["model_version"] == "1" and np.isfinite(rec["prediction"])
