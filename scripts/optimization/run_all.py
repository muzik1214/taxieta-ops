"""Reproducible experiments behind docs/OPTIMIZATION.md.

    python scripts/optimization/run_all.py            # all experiments (~15-25 min on a 4-core CPU)
    python scripts/optimization/run_all.py --only input_pipeline,architecture

Every experiment uses the same synthetic, TLC-shaped data (fixed seeds), the same
time-based split and the same evaluation, so differences come from the change
under test only. Results are written to docs/assets/optimization_results.json.
Re-run on real TLC data with --silver-dir data/silver.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import tensorflow as tf  # noqa: E402

from taxieta.config import load_params  # noqa: E402
from taxieta.data.clean import clean_trips  # noqa: E402
from taxieta.data.synthetic import make_trips, zone_table  # noqa: E402
from taxieta.features import FeatureBuilder  # noqa: E402
from taxieta.models.data import frame_to_dataset, parquet_dataset, split_xy  # noqa: E402
from taxieta.models.evaluate import regression_metrics  # noqa: E402
from taxieta.models.model import WarmupCosine, build_model, compile_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "optimization_results.json"
P = load_params()
CAT, NUM, TARGET = P["features"]["categorical"], P["features"]["numeric"], P["features"]["target"]
SEED = 42
EPOCHS = 8


# ------------------------------------------------------------------ data
def load_data(silver_dir: Path | None):
    if silver_dir:
        frames = [pd.read_parquet(p).assign(_m=p.stem[-7:]) for p in sorted(silver_dir.glob("*.parquet"))]
        df = pd.concat(frames, ignore_index=True)
        zones = pd.read_csv(silver_dir.parent / "reference" / "zones.csv")
    else:
        months = ["2023-07", "2023-08", "2023-09", "2023-10", "2023-11", "2023-12", "2024-01"]
        frames = [clean_trips(make_trips(45_000, m, seed=i), m)[0].assign(_m=m) for i, m in enumerate(months)]
        df = pd.concat(frames, ignore_index=True)
        zones = zone_table()
    hold_m = df["_m"].max()
    train = df[df["_m"] != hold_m].sort_values("pickup_datetime").reset_index(drop=True)
    hold = df[df["_m"] == hold_m].reset_index(drop=True)
    cut = int(len(train) * 0.9)
    fit, valid = train.iloc[:cut], train.iloc[cut:]
    fb = FeatureBuilder(zones).fit(fit)
    feat = [fb.transform(d).assign(**{TARGET: d[TARGET].to_numpy()}) for d in (fit, valid, hold)]
    return (*feat, fb, fit)


def make(xf, *, hidden=256, blocks=3, embeddings=True, numeric=NUM, dropout=0.15, head_init="mean"):
    vocab = {c: sorted(xf[c].astype(str).unique()) for c in CAT} if embeddings else {}
    x, _ = split_xy(xf, CAT, numeric, None)
    log_mean = float(np.log(xf[TARGET]).mean()) if head_init == "mean" else 0.0
    return build_model(vocab, numeric, x, P["model"]["embedding_dims"], hidden, blocks, dropout, 1e-5, log_mean)


def fit_eval(
    model,
    xf,
    xv,
    xh,
    *,
    batch=4096,
    lr=2e-3,
    epochs=EPOCHS,
    loss="huber",
    schedule="cosine",
    jit="auto",
    numeric=NUM,
    categorical=CAT,
):
    keras.utils.set_random_seed(SEED)
    steps = int(np.ceil(len(xf) / batch))
    sched = WarmupCosine(lr, steps, steps * epochs) if schedule == "cosine" else lr
    compile_model(model, sched, 1e-4, 5.0)
    if loss != "huber" or jit != "auto":
        model.compile(
            optimizer=keras.optimizers.AdamW(learning_rate=sched, weight_decay=1e-4, clipnorm=1.0),
            loss={"huber": keras.losses.Huber(5.0), "mse": "mse", "mae": "mae"}[loss],
            metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
            jit_compile=jit,
        )
    ds = frame_to_dataset(xf, categorical, numeric, TARGET, batch, shuffle=True, seed=SEED)
    dv = frame_to_dataset(xv, categorical, numeric, TARGET, batch, shuffle=False)
    t0 = time.perf_counter()
    hist = model.fit(ds, validation_data=dv, epochs=epochs, verbose=0)
    secs = time.perf_counter() - t0
    x, _ = split_xy(xh, categorical, numeric, None)
    m = regression_metrics(xh[TARGET], model.predict(x, batch_size=8192, verbose=0))
    return {
        "holdout_mae": round(m["mae"], 3),
        "holdout_rmse": round(m["rmse"], 3),
        "holdout_p90_ae": round(m["p90_ae"], 3),
        "holdout_bias": round(m["bias"], 3),
        "train_seconds": round(secs, 1),
        "seconds_per_epoch": round(secs / epochs, 2),
        "val_mae_curve": [round(v, 3) for v in hist.history["val_mae"]],
        "params": model.count_params(),
    }


# ------------------------------------------------------------------ experiments
def exp_input_pipeline(xf, **_):
    """Examples/second fed to the model for one epoch, no training (isolates the input pipeline)."""
    n = len(xf)
    x, y = split_xy(xf, CAT, NUM, TARGET)
    res = {}

    def drain(ds, label, limit=None):
        t0 = time.perf_counter()
        count = 0
        for xb, _ in ds:
            count += int(tf.shape(xb[NUM[0]])[0])
            if limit and count >= limit:
                break
        res[label] = {"examples_per_s": round(count / (time.perf_counter() - t0)), "examples": count}

    def gen():
        for i in range(n):
            yield {k: v[i] for k, v in x.items()}, y[i]

    sig = (
        {c: tf.TensorSpec((), tf.string) for c in CAT} | {c: tf.TensorSpec((), tf.float32) for c in NUM},
        tf.TensorSpec((), tf.float32),
    )
    drain(
        tf.data.Dataset.from_generator(gen, output_signature=sig).batch(4096),
        "1_python_generator_per_row",
        limit=100_000,
    )
    drain(tf.data.Dataset.from_tensor_slices((x, y)).batch(4096), "2_tensor_slices_batch")
    ds = tf.data.Dataset.from_tensor_slices((x, y)).cache().shuffle(200_000, seed=SEED).batch(4096)
    list(ds.take(1))
    drain(ds.prefetch(tf.data.AUTOTUNE), "3_cache_shuffle_batch_prefetch_epoch1")
    drain(ds.prefetch(tf.data.AUTOTUNE), "4_cache_shuffle_batch_prefetch_epoch2_cached")

    scratch = ROOT / "scripts" / "optimization" / "_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pandas(xf[[*CAT, *NUM, TARGET]].astype({c: str for c in CAT})),
        scratch / "f.parquet",
        row_group_size=65_536,
    )
    drain(parquet_dataset([scratch / "f.parquet"], CAT, NUM, TARGET, 4096), "5_parquet_record_batches_streaming")
    ds = frame_to_dataset(xf, CAT, NUM, TARGET, 4096, shuffle=True, seed=SEED)
    drain(ds, "6_index_shuffle_batch_gather_FINAL_epoch1")
    drain(ds, "7_index_shuffle_batch_gather_FINAL_epoch2")
    return res


def exp_architecture(xf, xv, xh, **_):
    """Ablation: what each architectural choice buys."""
    num_no_te = [c for c in NUM if c != "zone_pair_te"]
    out = {}
    out["B_mlp_numeric_only"] = fit_eval(
        make(xf, blocks=0, embeddings=False, numeric=num_no_te), xf, xv, xh, numeric=num_no_te, categorical=[]
    )
    out["C_mlp_plus_embeddings"] = fit_eval(make(xf, blocks=0, numeric=num_no_te), xf, xv, xh, numeric=num_no_te)
    out["D_plus_residual_blocks"] = fit_eval(make(xf, blocks=3, numeric=num_no_te), xf, xv, xh, numeric=num_no_te)
    out["E_plus_zone_pair_target_encoding_FINAL"] = fit_eval(make(xf), xf, xv, xh)
    return out


def exp_loss_and_target(xf, xv, xh, **_):
    return {
        "mse_loss": fit_eval(make(xf), xf, xv, xh, loss="mse"),
        "mae_loss": fit_eval(make(xf), xf, xv, xh, loss="mae"),
        "huber_loss_FINAL": fit_eval(make(xf), xf, xv, xh, loss="huber"),
        "huber_loss_head_bias_zero": fit_eval(make(xf, head_init="zero"), xf, xv, xh),
    }


def exp_optimizer(xf, xv, xh, **_):
    return {
        "constant_lr_2e-3": fit_eval(make(xf), xf, xv, xh, schedule="constant"),
        "warmup_cosine_2e-3_FINAL": fit_eval(make(xf), xf, xv, xh, schedule="cosine"),
        "warmup_cosine_8e-3": fit_eval(make(xf), xf, xv, xh, lr=8e-3),
    }


def exp_batch_size(xf, xv, xh, **_):
    out = {}
    for bs, lr in [(512, 1e-3), (2048, 2e-3), (4096, 2e-3), (16384, 4e-3)]:
        out[f"batch_{bs}_lr_{lr:g}"] = fit_eval(make(xf), xf, xv, xh, batch=bs, lr=lr)
    return out


def exp_width(xf, xv, xh, **_):
    """Right-sizing: the architecture ablation showed residual depth adds ~7x compute for ~1% MAE."""
    out = {}
    for hidden, blocks in [(64, 1), (64, 2), (128, 2), (256, 3)]:
        out[f"hidden_{hidden}_blocks_{blocks}_batch_2048"] = fit_eval(
            make(xf, hidden=hidden, blocks=blocks), xf, xv, xh, batch=2048, lr=2e-3
        )
    return out


def exp_xla(xf, xv, xh, **_):
    return {
        "jit_compile_off": fit_eval(make(xf), xf, xv, xh, jit=False, epochs=3),
        "jit_compile_on": fit_eval(make(xf), xf, xv, xh, jit=True, epochs=3),
    }


def exp_serving(xf, xv, xh, fb, fit_raw, **_):
    """Latency of the pieces on the request path."""
    model = make(xf)
    compile_model(model, 1e-3, 1e-4, 5.0)
    scratch = ROOT / "scripts" / "optimization" / "_scratch"
    from taxieta.models.packaging import export_saved_model

    path = export_saved_model(model, scratch / "sm", CAT, NUM)
    fn = tf.saved_model.load(str(path)).signatures["serving_default"]
    res = {}
    for bs in (1, 32, 256, 1024):
        x, _ = split_xy(xh.head(bs), CAT, NUM, None)
        t = {k: tf.constant(v.astype(str) if k in CAT else v) for k, v in x.items()}
        for _ in range(5):
            fn(**t)
        ts = []
        for _ in range(50):
            t0 = time.perf_counter()
            fn(**t)
            ts.append(time.perf_counter() - t0)
        res[f"savedmodel_batch_{bs}"] = {
            "p50_ms": round(np.median(ts) * 1e3, 2),
            "p95_ms": round(np.quantile(ts, 0.95) * 1e3, 2),
        }
        if bs in (1, 32):
            ts = []
            for _ in range(30):
                t0 = time.perf_counter()
                model.predict(x, verbose=0)
                ts.append(time.perf_counter() - t0)
            res[f"keras_predict_batch_{bs}"] = {"p50_ms": round(np.median(ts) * 1e3, 2)}
    row = fit_raw.head(1)
    ts = []
    for _ in range(200):
        t0 = time.perf_counter()
        fb.transform(row)
        ts.append(time.perf_counter() - t0)
    res["feature_transform_1_row"] = {"p50_ms": round(np.median(ts) * 1e3, 2)}
    return res


def exp_pandas(fit_raw, **_):
    """Vectorised NumPy vs row-wise apply for the haversine feature."""
    from taxieta.features.geo import haversine_mi

    z = zone_table().set_index("LocationID")
    df = fit_raw.head(100_000).copy()
    pu, do = df["pu_location_id"].astype(int), df["do_location_id"].astype(int)
    lat1, lon1, lat2, lon2 = (
        z.lat.reindex(pu).to_numpy(),
        z.lon.reindex(pu).to_numpy(),
        z.lat.reindex(do).to_numpy(),
        z.lon.reindex(do).to_numpy(),
    )
    t0 = time.perf_counter()
    haversine_mi(lat1, lon1, lat2, lon2)
    vec = time.perf_counter() - t0
    tmp = pd.DataFrame({"a": lat1, "b": lon1, "c": lat2, "d": lon2}).head(20_000)
    t0 = time.perf_counter()
    tmp.apply(lambda r: float(haversine_mi(r.a, r.b, r.c, r.d)), axis=1)
    row = (time.perf_counter() - t0) * 5  # scaled to 100k rows
    from taxieta.data.clean import downcast

    raw = make_trips(200_000, "2024-01", seed=0)
    mem_before = raw.memory_usage(deep=True).sum() / 1e6
    mem_after = downcast(raw).memory_usage(deep=True).sum() / 1e6
    t0 = time.perf_counter()
    clean_trips(raw, "2024-01")
    clean_s = time.perf_counter() - t0
    return {
        "haversine_100k_rows_vectorised_ms": round(vec * 1e3, 1),
        "haversine_100k_rows_row_apply_ms": round(row * 1e3, 0),
        "speedup": round(row / vec),
        "raw_200k_rows_memory_mb": round(mem_before, 1),
        "after_downcast_memory_mb": round(mem_after, 1),
        "clean_200k_rows_seconds": round(clean_s, 2),
    }


EXPERIMENTS = {
    "pandas": exp_pandas,
    "input_pipeline": exp_input_pipeline,
    "architecture": exp_architecture,
    "loss_and_target": exp_loss_and_target,
    "optimizer": exp_optimizer,
    "batch_size": exp_batch_size,
    "width": exp_width,
    "xla": exp_xla,
    "serving": exp_serving,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--silver-dir", type=Path, default=None)
    a = ap.parse_args()
    keras.utils.set_random_seed(SEED)
    xf, xv, xh, fb, fit_raw = load_data(a.silver_dir)
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    results["_meta"] = {
        "data": "synthetic TLC-shaped" if not a.silver_dir else str(a.silver_dir),
        "rows_train": len(xf),
        "rows_valid": len(xv),
        "rows_holdout": len(xh),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "gpus": len(tf.config.list_physical_devices("GPU")),
        "epochs_per_training_run": EPOCHS,
    }
    chosen = [s for s in a.only.split(",") if s] or list(EXPERIMENTS)
    for name in chosen:
        t0 = time.perf_counter()
        print(f"== {name}", flush=True)
        results[name] = EXPERIMENTS[name](xf=xf, xv=xv, xh=xh, fb=fb, fit_raw=fit_raw)
        print(json.dumps(results[name], indent=1)[:2000], f"\n({time.perf_counter() - t0:.0f}s)", flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
