"""MLflow Model Registry helpers: champion / challenger lifecycle.

Aliases, not stages: `champion` is what production serves, `challenger` is the
latest candidate. Serving resolves `models:/taxieta-duration@champion`, so a
promotion is one alias move, and a rollback is moving it back.

Promotion in production is not done by calling `promote()` by hand: the lifecycle
agent opens a PR that edits `deploy/model-release.yaml`; the CD workflow calls
`promote()` after a human approves the `prod` environment.
"""

from __future__ import annotations

import logging
from typing import Any

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from taxieta.config import get_settings, load_params
from taxieta.models.evaluate import regression_metrics

log = logging.getLogger(__name__)


def _client() -> MlflowClient:
    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    return MlflowClient()


def _cfg() -> dict[str, Any]:
    return load_params()["registry"]


def register_challenger(model_uri: str, run_id: str) -> str:
    cfg, client = _cfg(), _client()
    mv = mlflow.register_model(model_uri, cfg["model_name"], tags={"source_run": run_id})
    client.set_registered_model_alias(cfg["model_name"], cfg["challenger_alias"], mv.version)
    # First model ever: it is also the champion.
    if get_alias_version(cfg["champion_alias"]) is None:
        client.set_registered_model_alias(cfg["model_name"], cfg["champion_alias"], mv.version)
    log.info("registered %s v%s as %s", cfg["model_name"], mv.version, cfg["challenger_alias"])
    return str(mv.version)


def get_alias_version(alias: str) -> str | None:
    try:
        return str(_client().get_model_version_by_alias(_cfg()["model_name"], alias).version)
    except MlflowException:
        return None


def model_summary(version: str) -> dict[str, Any]:
    """Everything an agent or a reviewer needs to know about one version."""
    client = _client()
    mv = client.get_model_version(_cfg()["model_name"], version)
    if mv.run_id is None:
        raise ValueError(f"model version {version} has no source run")
    run = client.get_run(mv.run_id)
    return {
        "version": version,
        "run_id": mv.run_id,
        "aliases": list(mv.aliases),
        "created": mv.creation_timestamp,
        "metrics": run.data.metrics,
        "tags": run.data.tags,
    }


def compare_on_frame(frame: pd.DataFrame, target: str = "duration_min") -> dict[str, Any]:
    """Score champion and challenger on the same fresh data. Higher MAE = worse."""
    cfg = _cfg()
    out: dict[str, Any] = {}
    for alias in (cfg["champion_alias"], cfg["challenger_alias"]):
        version = get_alias_version(alias)
        if version is None:
            continue
        model = mlflow.pyfunc.load_model(f"models:/{cfg['model_name']}@{alias}")
        pred = model.predict(frame.drop(columns=[target]))
        out[alias] = {"version": version, **regression_metrics(frame[target].to_numpy(), pred)}
    champ, chall = out.get(cfg["champion_alias"]), out.get(cfg["challenger_alias"])
    if champ and chall and champ["version"] != chall["version"]:
        improvement = (champ["mae"] - chall["mae"]) / champ["mae"]
        out["relative_mae_improvement"] = improvement
        out["recommend_promotion"] = improvement >= cfg["promotion_min_improvement"]
    else:
        out["recommend_promotion"] = False
    return out


def promote(version: str) -> None:
    """Move the champion alias. Keeps the previous champion as `previous` for one-step rollback."""
    cfg, client = _cfg(), _client()
    current = get_alias_version(cfg["champion_alias"])
    if current:
        client.set_registered_model_alias(cfg["model_name"], "previous", current)
    client.set_registered_model_alias(cfg["model_name"], cfg["champion_alias"], version)
    log.info("promoted v%s to %s (previous=%s)", version, cfg["champion_alias"], current)


def rollback() -> str:
    prev = get_alias_version("previous")
    if prev is None:
        raise RuntimeError("no previous champion recorded")
    _client().set_registered_model_alias(_cfg()["model_name"], _cfg()["champion_alias"], prev)
    return prev
