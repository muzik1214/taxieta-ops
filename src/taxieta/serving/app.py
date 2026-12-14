"""FastAPI gateway.

Request path:  JSON -> Pydantic validation -> FeatureBuilder.transform (same code as
training) -> TF Serving -> response, with Prometheus metrics and an async
prediction log that feeds drift monitoring.

Run locally:
    TAXIETA_SERVING_BACKEND=local TAXIETA_MODEL_DIR=artifacts/serving \
        uvicorn taxieta.serving.app:app --port 8080
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from taxieta.config import get_settings
from taxieta.features import FeatureBuilder
from taxieta.serving.backends import Backend, LocalBackend, TFServingBackend
from taxieta.serving.schemas import ModelInfo, Prediction, PredictRequest, PredictResponse

log = logging.getLogger("taxieta.serving")

REQUESTS = Counter("taxieta_requests_total", "Prediction requests", ["status"])
LATENCY = Histogram(
    "taxieta_request_latency_seconds",
    "End-to-end /predict latency",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
MODEL_LATENCY = Histogram(
    "taxieta_model_latency_seconds",
    "Backend inference latency",
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5),
)
PRED_MINUTES = Histogram(
    "taxieta_predicted_minutes", "Distribution of predicted durations", buckets=(2, 5, 10, 15, 20, 30, 45, 60, 90, 120)
)
TRIPS = Counter("taxieta_trips_scored_total", "Trips scored")


class State:
    fb: FeatureBuilder
    backend: Backend
    meta: dict
    categorical: list[str]
    numeric: list[str]


state = State()


def _load(model_dir: Path) -> None:
    state.fb = FeatureBuilder.load(model_dir / "features.json")
    spec = json.loads((model_dir / "feature_spec.json").read_text())
    state.categorical, state.numeric = spec["categorical"], spec["numeric"]
    state.meta = json.loads((model_dir / "model.json").read_text())
    backend = os.environ.get("TAXIETA_SERVING_BACKEND", "tfserving")
    if backend == "local":
        sm = model_dir / "tfserving" / "taxieta" / state.meta["version"]
        state.backend = LocalBackend(str(sm))
    else:
        state.backend = TFServingBackend(get_settings().tf_serving_url)
    log.info("loaded model %s v%s with %s backend", state.meta["model_name"], state.meta["version"], state.backend.name)


@asynccontextmanager
async def lifespan(_: FastAPI):
    _load(Path(os.environ.get("TAXIETA_MODEL_DIR", str(get_settings().artifacts_dir / "serving"))))
    yield


app = FastAPI(
    title="TaxiETA API",
    version="0.1.0",
    lifespan=lifespan,
    description="Predicts NYC yellow-taxi trip duration in minutes.",
)


def _log_predictions(rows: list[dict], preds: np.ndarray, version: str, request_id: str) -> None:
    """Append-only JSONL, partitioned by date. A sidecar/cron ships it to ADLS for Evidently."""
    out_dir = get_settings().prediction_log_dir / datetime.now(UTC).strftime("dt=%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{os.getpid()}.jsonl", "a", encoding="utf-8") as fh:
        for row, p in zip(rows, preds, strict=True):
            fh.write(
                json.dumps(
                    {
                        **row,
                        "pickup_datetime": str(row["pickup_datetime"]),
                        "prediction": float(p),
                        "model_version": version,
                        "request_id": request_id,
                    }
                )
                + "\n"
            )


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest, background: BackgroundTasks, request: Request) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        rows = [t.model_dump() for t in req.trips]
        df = pd.DataFrame(rows).astype({"pu_location_id": str, "do_location_id": str, "vendor_id": str})
        x = state.fb.transform(df)
        inputs = {c: x[c].astype(str).tolist() for c in state.categorical}
        inputs |= {c: x[c].astype(float).tolist() for c in state.numeric}
        t1 = time.perf_counter()
        preds = await state.backend.predict(inputs)
        MODEL_LATENCY.observe(time.perf_counter() - t1)
    except Exception as exc:  # noqa: BLE001
        REQUESTS.labels(status="error").inc()
        log.exception("prediction failed")
        raise HTTPException(status_code=503, detail="model backend unavailable") from exc

    preds = np.clip(preds, 1.0, 240.0)  # business guardrail: never return a negative or absurd ETA
    for p in preds:
        PRED_MINUTES.observe(float(p))
    TRIPS.inc(len(rows))
    REQUESTS.labels(status="ok").inc()
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    background.add_task(_log_predictions, rows, preds, state.meta["version"], request_id)
    LATENCY.observe(time.perf_counter() - t0)
    return PredictResponse(
        model_version=state.meta["version"], predictions=[Prediction(duration_min=round(float(p), 2)) for p in preds]
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/ready")
async def ready() -> dict:
    if not hasattr(state, "backend"):
        raise HTTPException(503, "model not loaded")
    return {"status": "ready", "model_version": state.meta["version"]}


@app.get("/model-info", response_model=ModelInfo)
async def model_info() -> ModelInfo:
    return ModelInfo(**state.meta, backend=state.backend.name)


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
