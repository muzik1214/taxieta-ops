"""Pull the champion model from MLflow into the layouts serving needs.

Runs as the Helm init container (and `make fetch-model` locally):

    out/
      features.json                       <- FeatureBuilder state for the gateway
      model.json                          <- version metadata for /model-info
      tfserving/taxieta/<version>/...     <- SavedModel in the layout TF Serving watches
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from taxieta.config import get_settings, load_params


def fetch(out_dir: Path, alias: str | None = None) -> dict:
    s, reg = get_settings(), load_params()["registry"]
    alias = alias or reg["champion_alias"]
    mlflow.set_tracking_uri(s.mlflow_tracking_uri)
    mv = MlflowClient().get_model_version_by_alias(reg["model_name"], alias)
    local = Path(mlflow.artifacts.download_artifacts(f"models:/{reg['model_name']}@{alias}"))

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "tfserving" / "taxieta" / str(mv.version)
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(local / "artifacts" / "saved_model", target)
    shutil.copy(local / "artifacts" / "features.json", out_dir / "features.json")
    shutil.copy(local / "artifacts" / "feature_spec.json", out_dir / "feature_spec.json")
    meta = {"model_name": reg["model_name"], "alias": alias, "version": str(mv.version), "run_id": mv.run_id}
    (out_dir / "model.json").write_text(json.dumps(meta))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=get_settings().artifacts_dir / "serving")
    ap.add_argument("--alias", default=None)
    print(json.dumps(fetch(ap.parse_args().out, ap.parse_args().alias)))
