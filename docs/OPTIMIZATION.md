# TaxiETA Ops: TensorFlow Model, Optimization and Testing

How the trip-duration model was **built**, how it was **optimised** (with measurements, not assertions), and how it is **tested**. Every number below comes from `scripts/optimization/run_all.py`; the raw results are in [`assets/optimization_results.json`](assets/optimization_results.json). Rerun with `make benchmark`.

**Measurement setup.** Synthetic TLC-shaped data (seven months; 235,387 training rows, 26,155 validation rows, 43,546 holdout rows from the most recent month), Python 3.12, TensorFlow 2.22, Keras 3.16, 4 CPU cores, no GPU. Each training comparison runs 8 epochs from the same seed and is scored on the same holdout month.

> **Read the deltas with care.** Each training result is a single seed. Differences of about 1% MAE between runs are within run-to-run noise on this data; the doc says so wherever it matters. Throughput and latency results are large, repeatable effects. Rerun on real data with `python scripts/optimization/run_all.py --silver-dir data/silver`.

**Contents**

1. [Data preparation: pandas and NumPy](#1-data-preparation-pandas-and-numpy)
2. [Input pipeline: tf.data](#2-input-pipeline-tfdata)
3. [Architecture](#3-architecture)
4. [Right-sizing the network](#4-right-sizing-the-network)
5. [Loss, output head and initialisation](#5-loss-output-head-and-initialisation)
6. [Optimizer, learning-rate schedule and batch size](#6-optimizer-learning-rate-schedule-and-batch-size)
7. [Compilation, precision and distribution](#7-compilation-precision-and-distribution)
8. [Serving performance](#8-serving-performance)
9. [Testing the model](#9-testing-the-model)
10. [Summary of decisions](#10-summary-of-decisions)

---

## 1. Data preparation: pandas and NumPy

| Measurement | Result |
| --- | --- |
| Haversine distance, 100k rows, vectorised NumPy | **4.2 ms** |
| Same, row-wise `DataFrame.apply` | 1,816 ms (**427x slower**) |
| Raw month sample (200k rows) in memory | 36.4 MB |
| After `downcast()` (float64 to float32, smallest ints) | 24.0 MB (**34% less**) |
| Full cleaning of 200k raw rows (six named rules + report) | 0.15 s |

At 3 million rows a month the row-wise version would take about 55 seconds for one feature; the vectorised one takes about 0.13 s. Every cleaning rule and feature in the project is written as a whole-column NumPy or pandas expression for this reason (see `src/taxieta/data/clean.py` and `src/taxieta/features/build.py`).

---

## 2. Input pipeline: tf.data

**Question:** how fast can each `tf.data` design feed examples to the model? Measured by draining one epoch without training, which isolates the input pipeline from the model.

| Pipeline | Examples / s | vs textbook |
| --- | ---: | ---: |
| Python generator, one row at a time | 1,386 | 0.02x |
| `from_tensor_slices(...).batch()` (no shuffle) | 167,651 | 2.1x |
| Textbook: `from_tensor_slices().cache().shuffle(200k).batch().prefetch()`, epoch 1 | 81,203 | 1.0x |
| Same, epoch 2 (cache warm) | 99,437 | 1.2x |
| Parquet record batches streamed with pyarrow | 377,381 | 4.6x |
| **Index shuffle + batched `tf.gather` (final), epoch 1** | **1,141,746** | **14.1x** |
| **Same, epoch 2** | **1,302,434** | **16.0x** |

**What the measurement showed.** The textbook pipeline is *slower than not shuffling at all*: `shuffle()` moves each example, with 20 string and float columns, through a buffer one element at a time. Caching helps only a little because the shuffle runs after the cache.

**The fix** (`src/taxieta/models/data.py`): shuffle a vector of row *indices* once per epoch, batch the indices, and gather each whole batch with one vectorised `tf.gather` per column. It is still a full uniform shuffle every epoch, but nothing ever happens per example.

```python
def permutation(_):
    idx = tf.range(n, dtype=tf.int64)
    return tf.random.shuffle(idx, seed=seed) if shuffle else idx

def gather(idx):
    return {k: tf.gather(v, idx) for k, v in xt.items()}, tf.gather(yt, idx)

ds = tf.data.Dataset.from_tensors(0).map(permutation)            # re-evaluated each epoch
ds = ds.flat_map(lambda perm: tf.data.Dataset.from_tensor_slices(perm).batch(batch_size))
return ds.map(gather, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
```

**Does it matter for training speed here?** On this CPU, the final model trains at about 85k examples/s (235k rows in 2.8 s per epoch). The textbook pipeline delivers 81k/s, so it would have capped training at the input rate; at 1.1M/s the input pipeline is no longer a factor. On a GPU, where the step is one to two orders of magnitude faster, the textbook pipeline would starve the accelerator outright. `prefetch(AUTOTUNE)` overlaps input preparation with the training step in both cases.

**For data that does not fit in memory**, `parquet_dataset()` streams pyarrow record batches (already batched, so again nothing per example) at about 380k examples/s and shuffles at the batch level across files.

---

## 3. Architecture

### 3.1 The model

```
categorical ids --StringLookup--> Embedding --+
numeric -------- Normalization ---------------+--> Concatenate --> Dense(stem, GELU)
                                                     --> N x ResidualBlock (pre-LayerNorm)
                                                     --> LayerNorm --> Dense(1, float32) --> exp --> minutes
```

```python
@keras.saving.register_keras_serializable(package="taxieta")
class ResidualBlock(layers.Layer):
    """x + Dropout(Dense(GELU(Dense(LayerNorm(x)))))  - pre-norm residual MLP block."""

    def call(self, x, training=None):
        h = self.fc2(self.fc1(self.norm(x)))
        return x + self.drop(h, training=training)
```

Design choices and the reason for each:

| Choice | Why |
| --- | --- |
| `StringLookup` and `Normalization` **inside** the graph | Vocabularies and mean/variance are learned from training data and saved in the SavedModel. Serving cannot apply a different normalisation, which removes the most common source of training/serving skew. |
| Embeddings for pickup zone (16-d), dropoff zone (16-d), boroughs (3-d), vendor (2-d) | 263 zones are too many for one-hot; embeddings let similar zones share statistics. One OOV bucket handles zones never seen in training. |
| Pre-LayerNorm residual blocks with a 2x GELU expansion | Stable gradients at depth and at large batch sizes; LayerNorm (unlike BatchNorm) behaves identically in training and serving. |
| L2 on dense kernels, dropout 0.15 | Light regularisation; the time-based validation split is the real guard against overfitting. |
| Custom serialisable `Exp` layer for the output (not a `Lambda`) | `Lambda` layers do not serialise safely in Keras 3. |
| Final `Dense` pinned to `float32` | With mixed precision, the output and the `exp` stay in float32 so they cannot overflow or underflow. |

### 3.2 Ablation: what each part buys

Each row adds one thing to the row above; same data, seed and 8 epochs.

| Variant | Holdout MAE (min) | RMSE | p90 abs. error | Params | s / epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| B. MLP, numeric features only | 5.986 | 10.31 | 13.78 | 4,638 | 1.4 |
| C. + zone and borough embeddings | 5.929 | 10.22 | 13.71 | 23,374 | 1.5 |
| D. + 3 residual blocks, 256 wide | 5.919 | 10.21 | 14.09 | 813,646 | 9.6 |
| E. + zone-pair target encoding | 5.929 | 10.18 | 13.91 | 813,904 | 10.5 |

**Reading it honestly.** Embeddings give the clearest gain (about 1% MAE) for almost no cost. A 256-wide, 3-block residual stack adds 35x the parameters and 7x the time per epoch for an improvement inside the noise. On real TLC data, where zone-to-zone routes carry far more structure than in the synthetic generator, the deeper network and the target encoding have more to learn, so the ablation should be rerun there before drawing a final conclusion. On this data, the finding drives the next section.

---

## 4. Right-sizing the network

The ablation suggested the 256-wide network was oversized, so a width/depth sweep was run (batch 2048, learning rate 2e-3, 8 epochs):

| Hidden units | Residual blocks | Holdout MAE | RMSE | p90 | Params | s / epoch |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1 | 5.945 | 10.17 | 14.27 | 29,008 | 2.0 |
| **64** | **2** | **5.905** | **10.15** | **14.18** | **45,712** | **2.8** |
| 128 | 2 | 5.981 | 10.30 | 14.54 | 148,432 | 4.1 |
| 256 | 3 | 5.897 | 10.12 | 14.05 | 813,904 | 11.4 |

**Decision: 64 units, 2 residual blocks.** It matches the 256-wide model within 0.01 minutes of MAE with **18x fewer parameters** and **4x faster epochs**, which also means cheaper retraining every month and a smaller, faster SavedModel. `configs/params.yaml` was changed accordingly. Because the larger model is only a config change away, the sweep is part of the monthly evaluation playbook for real data.

---

## 5. Loss, output head and initialisation

**Target.** Trip durations are right-skewed (most trips 5 to 20 minutes, a long tail to 3 hours). The network predicts **log-minutes** and the `Exp` layer converts back, so:

* predictions are always positive (an earlier `expm1` head could output values between −1 and 0 for an untrained net; a test caught it, see section 9);
* the network works in a space where a 10% error is the same size for short and long trips.

The loss is computed in **minutes**, which is the unit the business cares about.

| Loss (on minutes, log head) | Holdout MAE | RMSE | p90 | Bias |
| --- | ---: | ---: | ---: | ---: |
| MSE | 5.958 | **10.03** | 14.05 | +0.76 |
| MAE | 5.935 | 10.23 | 14.02 | +0.26 |
| **Huber, delta 5 min (final)** | **5.929** | 10.18 | **13.91** | +0.50 |

MSE gives the best RMSE (it is what MSE optimises) and MAE the lowest bias, but **Huber is the best compromise**: lowest MAE and p90 error, and it is robust to the long-trip tail without ignoring it. The differences are small; the choice is made on robustness to outliers as much as on the numbers.

**Head initialisation** has a much bigger effect than the loss choice:

| Output-layer initialisation | Holdout MAE | Bias |
| --- | ---: | ---: |
| Bias = 0 (Keras default) | 6.606 | +2.95 |
| **Bias = mean log-duration of the training set, kernel = 0 (final)** | **5.929** | +0.50 |

With the default, the untrained network predicts exp(0) = 1 minute for every trip and spends early epochs learning a constant; with the data-driven bias and a zero kernel, it starts at the geometric-mean trip and every gradient step goes into structure. Same compute, **10% lower MAE** after 8 epochs.

**Baseline objective.** The LightGBM baseline was given the same advantage: it is fitted on the log target. On this data, L2 on log-duration beat L1 (holdout MAE 7.22 vs 8.25 in a side test), so the baseline uses L2.

---

## 6. Optimizer, learning-rate schedule and batch size

**Optimizer.** AdamW (decoupled weight decay 1e-4) with gradient clipping at a global norm of 1.0. Clipping protects against the occasional extreme batch of long trips.

**Schedule.** Linear warm-up for one epoch, then cosine decay to 5% of the peak (`WarmupCosine` in `model.py`).

| Schedule | Holdout MAE | p90 | Validation MAE by epoch |
| --- | ---: | ---: | --- |
| Constant 2e-3 | 6.239 | 15.16 | 6.02, 6.62, 6.30, 6.04, 5.92, 6.11, 6.35, 6.35 |
| **Warm-up + cosine, peak 2e-3 (final)** | **5.929** | **13.91** | 6.19, 6.31, 6.42, 6.32, 6.05, 6.16, 5.90, 5.97 |
| Warm-up + cosine, peak 8e-3 | 6.331 | 15.08 | 6.63, 8.19, 7.02, 5.99, 7.04, 6.05, 6.12, 6.30 |

The constant rate finds a good region early but keeps bouncing around it; the cosine decay settles in during the last epochs (−5% MAE). A 4x higher peak is unstable (validation MAE jumps to 8.19 in epoch 2) even with warm-up and clipping.

**Batch size** (peak learning rate scaled with batch size):

| Batch | Peak LR | Holdout MAE | s / epoch |
| ---: | ---: | ---: | ---: |
| 512 | 1e-3 | **5.849** | 18.4 |
| **2048 (final)** | 2e-3 | 5.897 | 11.1 |
| 4096 | 2e-3 | 5.929 | 10.3 |
| 16384 | 4e-3 | 6.121 | 7.6 |

Small batches generalise slightly better but take 1.7x longer per epoch on this CPU; very large batches lose about 4% MAE in a fixed epoch budget (their first-epoch validation MAE was 10.9). **2048 was chosen** as the knee of the curve (was 4096 before this sweep). On a GPU, larger batches become more attractive; rerun this table there.

**Early stopping** (`patience=4`, `restore_best_weights=True`) on validation MAE and `TerminateOnNaN` guard every production run.

---

## 7. Compilation, precision and distribution

**XLA (`jit_compile`).**

| Setting | s / epoch | Holdout MAE |
| --- | ---: | ---: |
| `jit_compile=False` | 9.0 | 5.943 |
| `jit_compile=True` | 10.3 | 5.943 |

Identical results and no speed-up. The reason is structural: `StringLookup` runs string hash-table ops that XLA cannot compile, so the graph is split around them and the compiled clusters are small. The project uses `jit_compile="auto"`. If GPU training becomes the norm, the next step is to move string-to-id lookup into the `tf.data` pipeline so the model graph is numeric only and fully compilable, keeping a lookup in the serving signature.

**Mixed precision.** `configure_runtime()` sets the `mixed_float16` policy automatically when a GPU is present (`mixed_precision: auto`) and float32 otherwise; CPUs gain nothing from float16. The output layer is pinned to float32 regardless. Not measured here (no GPU in this environment).

**Distribution.** The model is built inside `strategy.scope()`; with more than one GPU the strategy is `MirroredStrategy` and the global batch size is multiplied by the replica count. With one or no GPU the default strategy is used, so the same code runs everywhere.

**Determinism.** `keras.utils.set_random_seed()` seeds Python, NumPy and TensorFlow; the `tf.data` shuffle takes the same seed. Two runs of the benchmark with the same settings produce identical metrics (the XLA pair above is an example).

**Profiling.** `python -m taxieta.models.train --profile` attaches a TensorBoard profiler callback for steps 5 to 15 and logs the trace to MLflow, which is how input-bound versus compute-bound steps are checked.

---

## 8. Serving performance

| Request-path step | p50 | p95 |
| --- | ---: | ---: |
| `model.predict()`, 1 trip (Keras) | 112 ms | |
| **SavedModel `serving_default`, 1 trip** | **1.6 ms** | 2.1 ms |
| SavedModel, 32 trips | 1.9 ms | 2.4 ms |
| SavedModel, 256 trips | 6.2 ms | 8.1 ms |
| SavedModel, 1,024 trips | 12.8 ms | 17.1 ms |
| Feature transform, 1 trip (before) | 18.2 ms | |
| **Feature transform, 1 trip (after)** | **1.0 ms** | |

Three findings:

1. **Never call `model.predict()` per request.** It builds a `tf.data` pipeline and a new execution context on every call: 112 ms of overhead for one row. The exported concrete function costs 1.6 ms. TF Serving calls the same signature.
2. **Batching is nearly free.** 32 trips cost about the same as one; 1,024 trips take 12.8 ms (about 80,000 predictions per second on one CPU core set), which is why the API accepts batches of up to 1,000 trips.
3. **The feature code was the real bottleneck.** After the model export, the single-row `FeatureBuilder.transform` took 18 ms, ten times the model. Profiling showed half of it was recomputing the US holiday calendar on every call, and most of the rest was assigning 20 columns into a DataFrame one by one. The fix: compute the holiday calendar once per process (`lru_cache`), use prebuilt dictionaries for zone lookups, build every feature as a NumPy array and construct the DataFrame once. **18.2 ms to 1.0 ms**, with the full batch path also faster (193k rows in 0.32 s). The skew-guard test (single row equals batch row) and the save/load test pass unchanged.

End to end, the model and feature steps of a single-trip request now take about 3 ms; the rest of the latency budget belongs to the network and FastAPI.

---

## 9. Testing the model

The model has its own tests (`tests/unit/test_model.py`), plus the end-to-end test:

| Test | What it protects against |
| --- | --- |
| `test_forward_pass_shape_and_positive` | Wrong output shape; negative durations. This test caught the original `expm1` head producing values below zero, which led to the `Exp` head. |
| `test_initial_prediction_is_geometric_mean` | Regressions in the head initialisation that section 5 shows is worth 10% MAE |
| `test_unseen_zone_maps_to_oov_not_error` | A new zone id crashing serving instead of using the OOV bucket |
| `test_one_epoch_reduces_loss` | A model that compiles but does not learn (wrong loss wiring, frozen layers, broken input pipeline) |
| `test_saved_model_signature_matches_keras` | **The exported SavedModel and the Keras model disagreeing.** Serving uses the export, so this is the test that guarantees what was evaluated is what is served. |
| `test_warmup_cosine_schedule` | Schedule boundaries: 0 at step 0, peak after warm-up, 5% floor at the end, monotonic decay |
| `test_single_row_equals_batch_row` (features) | Training/serving skew from the feature code |
| `tests/integration/test_training_e2e.py` | Train, register in MLflow, load by alias, predict, second run, compare, promote, roll back |

Model *quality* is tested by gates rather than unit tests:

* **Baseline gate:** the TF model must be within 2% of the LightGBM baseline's holdout MAE or it is not registered.
* **Champion gate:** a challenger must beat the champion by at least 1% MAE on the newest data to be proposed for promotion.
* **Segment check:** holdout MAE per pickup borough is logged as an MLflow table on every run, so a model that wins on average but loses on airports or Staten Island is visible in review.
* **Canary gate:** in production, the challenger serves 10% of traffic for 15 minutes and is promoted only if its error rate and p95 latency stay in line with the stable release.

---

## 10. Summary of decisions

| Area | Decision | Evidence |
| --- | --- | --- |
| Feature code | Vectorised NumPy/pandas only | 427x faster haversine |
| Memory | Downcast on read | 34% less memory |
| Input pipeline | Index shuffle + batched gather + prefetch | 14x the textbook pipeline |
| Architecture | Embeddings + pre-norm residual MLP, in-graph preprocessing | Ablation; skew-free export |
| Size | 64 units, 2 blocks (from 256 and 3) | Same MAE, 18x fewer params, 4x faster |
| Head | Log-minutes with `Exp`, bias at mean log-duration, zero kernel | 10% lower MAE at equal compute; always positive |
| Loss | Huber, delta 5 minutes | Lowest MAE and p90 |
| Optimizer | AdamW, clipnorm 1.0, warm-up + cosine at 2e-3 | 5% lower MAE than constant LR; 8e-3 unstable |
| Batch | 2048 (from 4096) | Knee of accuracy vs time |
| XLA | `auto` | No gain with string lookups in-graph |
| Mixed precision | Automatic on GPU only | No benefit on CPU |
| Serving | SavedModel signature via TF Serving, batched requests | 1.6 ms vs 112 ms for `predict()` |
| Serving features | Cached holidays, dict lookups, one DataFrame build | 18x faster single-row transform |
