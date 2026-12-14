"""tf.data input pipelines.

Two entry points:
* `frame_to_dataset` - in-memory DataFrame -> Dataset (a few months fit in RAM).
* `parquet_dataset` - streams feature parquet shards with pyarrow so a year of trips
  never has to fit in RAM. Used by the Kubeflow training component.

Both follow the same performance rule (measured in docs/OPTIMIZATION.md): work on
whole batches, never on single examples, and prefetch(AUTOTUNE) so the CPU prepares
batch N+1 while the accelerator trains on batch N.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE


def split_xy(
    df: pd.DataFrame, categorical: Sequence[str], numeric: Sequence[str], target: str | None
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    x = {c: df[c].astype(str).to_numpy(dtype=object) for c in categorical}
    x |= {c: df[c].to_numpy(dtype=np.float32) for c in numeric}
    y = df[target].to_numpy(dtype=np.float32) if target else None
    return x, y


def frame_to_dataset(
    df: pd.DataFrame,
    categorical: Sequence[str],
    numeric: Sequence[str],
    target: str,
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
) -> tf.data.Dataset:
    """In-memory DataFrame -> batched Dataset using index shuffling + vectorised gather.

    The textbook `from_tensor_slices(...).shuffle(buffer).batch(n)` moves every
    example through the shuffle buffer one at a time. With 20 string and float
    columns that capped input throughput at ~0.1M examples/s on 4 CPU cores.
    Shuffling a vector of row indices instead and gathering whole batches with one
    `tf.gather` per column gives a full per-epoch shuffle at ~0.75M examples/s
    (docs/OPTIMIZATION.md, section 2).
    """
    x, y = split_xy(df, categorical, numeric, target)
    xt = {k: tf.constant(v.astype(str) if k in categorical else v) for k, v in x.items()}
    yt = tf.constant(y)
    n = len(df)

    def permutation(_):
        idx = tf.range(n, dtype=tf.int64)
        return tf.random.shuffle(idx, seed=seed) if shuffle else idx

    def gather(idx):
        return {k: tf.gather(v, idx) for k, v in xt.items()}, tf.gather(yt, idx)

    ds = tf.data.Dataset.from_tensors(0).map(permutation)  # re-evaluated each epoch -> new order
    ds = ds.flat_map(lambda perm: tf.data.Dataset.from_tensor_slices(perm).batch(batch_size))
    return ds.map(gather, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)


def _parquet_batches(paths: Sequence[str | Path], columns: list[str], batch_size: int) -> Iterator[dict]:
    for p in paths:
        for rb in pq.ParquetFile(p).iter_batches(batch_size=batch_size, columns=columns):
            yield rb.to_pydict()


def parquet_dataset(
    paths: Sequence[str | Path],
    categorical: Sequence[str],
    numeric: Sequence[str],
    target: str,
    batch_size: int,
    shuffle_buffer: int = 16,
) -> tf.data.Dataset:
    """Stream already-featurised parquet in record batches (already batched -> no per-row overhead)."""
    columns = [*categorical, *numeric, target]
    sig = {c: tf.TensorSpec([None], tf.string) for c in categorical}
    sig |= {c: tf.TensorSpec([None], tf.float32) for c in numeric}
    sig[target] = tf.TensorSpec([None], tf.float32)

    def gen():
        for b in _parquet_batches(paths, columns, batch_size):
            out = {c: np.asarray(b[c], dtype=object).astype(str) for c in categorical}
            out |= {c: np.asarray(b[c], dtype=np.float32) for c in [*numeric, target]}
            yield out

    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    ds = ds.map(lambda d: ({k: v for k, v in d.items() if k != target}, d[target]), num_parallel_calls=AUTOTUNE)
    if shuffle_buffer:
        ds = ds.shuffle(shuffle_buffer)  # shuffles whole batches: cheap, good enough across months
    return ds.prefetch(AUTOTUNE)
