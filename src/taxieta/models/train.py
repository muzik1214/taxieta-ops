"""Training entry point: features -> baseline + TensorFlow model -> MLflow.

Run locally:
    python -m taxieta.models.train --synthetic            # no downloads, ~1-2 min on a laptop CPU
    python -m taxieta.models.train --silver-dir data/silver

In the platform the Kubeflow `train` component calls `run_training()` directly.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import keras
import mlflow
import numpy as np
import pandas as pd
import tensorflow as tf

import taxieta
from taxieta.config import get_settings, load_params
from taxieta.data.clean import clean_trips
from taxieta.data.synthetic import make_trips, zone_table
from taxieta.features import FeatureBuilder
from taxieta.models.baseline import predict_baseline, train_baseline
from taxieta.models.data import frame_to_dataset, split_xy
from taxieta.models.evaluate import regression_metrics, segment_metrics
from taxieta.models.model import WarmupCosine, build_model, compile_model
from taxieta.models.packaging import export_saved_model

log = logging.getLogger(__name__)


class MlflowEpochLogger(keras.callbacks.Callback):
    """Log every epoch's metrics and learning rate to the active MLflow run."""

    def on_epoch_end(self, epoch, logs=None):
        logs = dict(logs or {})
        lr = self.model.optimizer.learning_rate
        logs["lr"] = float(lr.numpy() if hasattr(lr, "numpy") else lr)
        mlflow.log_metrics({f"epoch_{k}": float(v) for k, v in logs.items()}, step=epoch)


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001 - not a git checkout (e.g. inside a container)
        return os.environ.get("GIT_SHA", "unknown")


def configure_runtime(cfg: dict[str, Any]) -> tf.distribute.Strategy:
    """Seeds, precision policy and distribution strategy in one place."""
    keras.utils.set_random_seed(cfg["seed"])
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    use_mp = cfg["mixed_precision"] is True or (cfg["mixed_precision"] == "auto" and bool(gpus))
    keras.mixed_precision.set_global_policy("mixed_float16" if use_mp else "float32")
    strategy = tf.distribute.MirroredStrategy() if len(gpus) > 1 else tf.distribute.get_strategy()
    log.info("GPUs=%d mixed_precision=%s replicas=%d", len(gpus), use_mp, strategy.num_replicas_in_sync)
    return strategy


def load_frames(
    silver_dir: Path | None, synthetic: bool, params: dict, synthetic_months: list[str] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list]:
    """Return (train, holdout, zones, cleaning_reports). Split is by TIME, never random."""
    reports = []
    if synthetic:
        zones = zone_table()
        frames = []
        months = synthetic_months or params["data"]["train_months"][-6:] + params["data"]["holdout_months"]
        for m in months:
            seed = int(m.replace("-", ""))  # same month -> same trips, whichever window it is in
            clean, rep = clean_trips(make_trips(40_000, m, seed=seed), m, params)
            frames.append(clean.assign(_month=m))
            reports.append(rep.as_dict())
        df = pd.concat(frames, ignore_index=True)
    else:
        assert silver_dir is not None
        zones = pd.read_csv(silver_dir.parent / "reference" / "zones.csv")
        df = pd.concat(
            [pd.read_parquet(p).assign(_month=p.stem[-7:]) for p in sorted(silver_dir.glob("*.parquet"))],
            ignore_index=True,
        )
    # Holdout = configured months if present, otherwise the most recent month (what we'd deploy on next).
    holdout_months = set(params["data"]["holdout_months"]) & set(df["_month"].unique())
    if not holdout_months:
        holdout_months = {df["_month"].max()}
    if df["_month"].nunique() < 2:
        raise ValueError("need at least two months of data: one to train, one held out")
    holdout = df[df["_month"].isin(holdout_months)].drop(columns="_month")
    train = df[~df["_month"].isin(holdout_months)].drop(columns="_month")
    return train.reset_index(drop=True), holdout.reset_index(drop=True), zones, reports


def run_training(
    silver_dir: Path | None = None,
    synthetic: bool = False,
    epochs: int | None = None,
    register: bool = True,
    profile: bool = False,
    tags: dict[str, str] | None = None,
    synthetic_months: list[str] | None = None,
) -> dict[str, Any]:
    params = load_params()
    settings = get_settings()
    fcfg, mcfg, tcfg = params["features"], params["model"], params["training"]
    cat, num, target = fcfg["categorical"], fcfg["numeric"], fcfg["target"]
    epochs = epochs or tcfg["epochs"]

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
    strategy = configure_runtime(tcfg)

    train_df, holdout_df, zones, reports = load_frames(silver_dir, synthetic, params, synthetic_months)
    # Validation = the most recent 10% of the training window (time-ordered, no leakage).
    train_df = train_df.sort_values("pickup_datetime").reset_index(drop=True)
    cut = int(len(train_df) * 0.9)
    fit_df, valid_df = train_df.iloc[:cut], train_df.iloc[cut:]

    fb = FeatureBuilder(zones=zones, smoothing=fcfg["target_encoding_smoothing"], target=target).fit(fit_df)
    xf, xv, xh = (fb.transform(d).assign(**{target: d[target].to_numpy()}) for d in (fit_df, valid_df, holdout_df))

    with mlflow.start_run(run_name=f"train-{time.strftime('%Y%m%d-%H%M%S')}") as run:
        mlflow.set_tags(
            {
                "git_sha": _git_sha(),
                "taxieta_version": taxieta.__version__,
                "data_source": "synthetic" if synthetic else str(silver_dir),
                **(tags or {}),
            }
        )
        mlflow.log_params(
            {
                "rows_train": len(xf),
                "rows_valid": len(xv),
                "rows_holdout": len(xh),
                "epochs": epochs,
                **{f"model.{k}": v for k, v in mcfg.items() if k != "embedding_dims"},
                **{f"train.{k}": v for k, v in tcfg.items()},
            }
        )
        if reports:
            mlflow.log_dict({"cleaning": reports}, "data/cleaning_reports.json")

        # ---- 1. baseline ----
        t0 = time.perf_counter()
        gbm = train_baseline(xf, xv, cat, num, target, seed=tcfg["seed"])
        base_pred = predict_baseline(gbm, xh, cat, num)
        base_metrics = regression_metrics(xh[target], base_pred)
        mlflow.log_metrics({f"baseline_{k}": v for k, v in base_metrics.items()})
        mlflow.log_metric("baseline_train_seconds", time.perf_counter() - t0)

        # ---- 2. TensorFlow model ----
        bs = tcfg["batch_size"] * strategy.num_replicas_in_sync
        ds_train = frame_to_dataset(xf, cat, num, target, bs, shuffle=True, seed=tcfg["seed"])
        ds_valid = frame_to_dataset(xv, cat, num, target, bs, shuffle=False)
        steps_per_epoch = int(np.ceil(len(xf) / bs))
        vocab = {c: sorted(xf[c].astype(str).unique()) for c in cat}
        x_np, _ = split_xy(xf, cat, num, None)

        with strategy.scope():
            model = build_model(
                vocab,
                num,
                x_np,
                mcfg["embedding_dims"],
                mcfg["hidden_units"],
                mcfg["residual_blocks"],
                mcfg["dropout"],
                mcfg["l2"],
                target_log_mean=float(np.log(xf[target]).mean()),
            )
            schedule = WarmupCosine(
                tcfg["learning_rate"], steps_per_epoch * tcfg["warmup_epochs"], steps_per_epoch * epochs
            )
            compile_model(model, schedule, tcfg["weight_decay"], mcfg["huber_delta"])
        mlflow.log_param("tf_trainable_params", model.count_params())

        workdir = Path(tempfile.mkdtemp(prefix="taxieta-"))
        callbacks: list[keras.callbacks.Callback] = [
            keras.callbacks.EarlyStopping(
                monitor="val_mae", patience=tcfg["early_stopping_patience"], restore_best_weights=True, mode="min"
            ),
            keras.callbacks.TerminateOnNaN(),
            MlflowEpochLogger(),
        ]
        if profile:
            callbacks.append(keras.callbacks.TensorBoard(log_dir=str(workdir / "tb"), profile_batch=(5, 15)))

        t0 = time.perf_counter()
        hist = model.fit(ds_train, validation_data=ds_valid, epochs=epochs, callbacks=callbacks, verbose=2)
        train_seconds = time.perf_counter() - t0

        xh_np, _ = split_xy(xh, cat, num, None)
        tf_pred = model.predict(xh_np, batch_size=bs, verbose=0)
        tf_metrics = regression_metrics(xh[target], tf_pred)
        mlflow.log_metrics({f"holdout_{k}": v for k, v in tf_metrics.items()})
        mlflow.log_metrics(
            {
                "tf_train_seconds": train_seconds,
                "tf_epochs_run": len(hist.history["loss"]),
                "tf_seconds_per_epoch": train_seconds / len(hist.history["loss"]),
            }
        )
        seg = segment_metrics(xh, xh[target].to_numpy(), tf_pred)
        mlflow.log_table(seg, "eval/holdout_mae_by_borough.json")
        if profile:
            mlflow.log_artifacts(str(workdir / "tb"), "tensorboard")

        # ---- 3. package ----
        sm_dir = export_saved_model(model, workdir / "saved_model", cat, num)
        fb.save(workdir / "features.json")
        (workdir / "feature_spec.json").write_text(json.dumps({"categorical": cat, "numeric": num, "target": target}))
        example = holdout_df.drop(columns=[target]).head(5)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=str(Path(__file__).with_name("pyfunc_entry.py")),  # models-from-code
            artifacts={
                "saved_model": str(sm_dir),
                "features": str(workdir / "features.json"),
                "feature_spec": str(workdir / "feature_spec.json"),
            },
            code_paths=[str(Path(taxieta.__file__).parent)],
            input_example=example,
            pip_requirements=["tensorflow-cpu", "pandas", "numpy", "pyarrow", "pyyaml", "pydantic-settings", "mlflow"],
        )
        mlflow.log_artifacts(str(sm_dir), "tf_saved_model")  # what TF Serving pulls

        summary: dict[str, Any] = {
            "run_id": run.info.run_id,
            "model_uri": info.model_uri,
            "baseline": base_metrics,
            "tensorflow": tf_metrics,
            "beats_baseline": tf_metrics["mae"] <= base_metrics["mae"] * 1.02,
        }
        mlflow.log_dict(summary, "summary.json")

        if register and summary["beats_baseline"]:
            from taxieta.registry import register_challenger

            summary["model_version"] = register_challenger(info.model_uri, run.info.run_id)
        elif register:
            log.warning("TF model did not beat the baseline within 2%%; not registering.")
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--silver-dir", type=Path, default=None)
    ap.add_argument("--synthetic", action="store_true", help="train on generated TLC-shaped data")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--profile", action="store_true", help="capture a TensorBoard profile")
    a = ap.parse_args()
    if not a.synthetic and a.silver_dir is None:
        a.silver_dir = get_settings().data_dir / "silver"
    out = run_training(a.silver_dir, a.synthetic, a.epochs, not a.no_register, a.profile)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
