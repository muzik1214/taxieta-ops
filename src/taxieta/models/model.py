"""Keras model for trip duration.

Architecture (functional API):

    categorical ids --StringLookup--> Embedding --+
    numeric -------- Normalization ---------------+--> concat --> Dense(stem)
                                                          --> N x ResidualBlock
                                                          --> Dense(1, float32) --> exp --> minutes

Engineering choices (details and measurements in docs/OPTIMIZATION.md):
* Preprocessing layers live INSIDE the graph. Vocabularies and mean/variance are
  learned from training data and exported with the SavedModel, so serving cannot
  drift from training.
* Residual MLP blocks with pre-activation LayerNorm train stably at depth and with
  large batches.
* The head predicts log-duration and exponentiates. Durations are right-skewed;
  learning in log space plus a Huber loss in minutes keeps long trips from
  dominating the gradients.
* The last layer is pinned to float32 so mixed precision cannot underflow the output.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import keras
import numpy as np
import tensorflow as tf
from keras import layers


@keras.saving.register_keras_serializable(package="taxieta")
class ResidualBlock(layers.Layer):
    """x + Dropout(Dense(GELU(Dense(LayerNorm(x)))))  - pre-norm residual MLP block."""

    def __init__(self, units: int, dropout: float, l2: float, **kwargs):
        super().__init__(**kwargs)
        self.units, self.dropout, self.l2 = units, dropout, l2
        reg = keras.regularizers.L2(l2) if l2 else None
        self.norm = layers.LayerNormalization()
        self.fc1 = layers.Dense(units * 2, activation="gelu", kernel_regularizer=reg)
        self.fc2 = layers.Dense(units, kernel_regularizer=reg)
        self.drop = layers.Dropout(dropout)

    def call(self, x, training=None):
        h = self.fc2(self.fc1(self.norm(x)))
        return x + self.drop(h, training=training)

    def get_config(self):
        return super().get_config() | {"units": self.units, "dropout": self.dropout, "l2": self.l2}


@keras.saving.register_keras_serializable(package="taxieta")
class Exp(layers.Layer):
    """log-minutes (batch, 1) -> minutes (batch,). Strictly positive. Serialisable, unlike a Lambda."""

    def __init__(self, **kwargs):
        kwargs.setdefault("dtype", "float32")
        super().__init__(**kwargs)

    def call(self, x):
        return tf.squeeze(tf.math.exp(x), axis=-1)


def build_model(
    vocabularies: Mapping[str, Sequence[str]],
    numeric: Sequence[str],
    numeric_data: Mapping[str, np.ndarray],
    embedding_dims: Mapping[str, int],
    hidden_units: int = 256,
    residual_blocks: int = 3,
    dropout: float = 0.1,
    l2: float = 0.0,
    target_log_mean: float = 2.5,
) -> keras.Model:
    inputs: dict[str, keras.Input] = {}
    encoded = []

    for name, vocab in vocabularies.items():
        inp = keras.Input(shape=(), dtype="string", name=name)
        inputs[name] = inp
        lookup = layers.StringLookup(vocabulary=list(vocab), num_oov_indices=1, name=f"{name}_lookup")
        dim = int(embedding_dims.get(name, 4))
        emb = layers.Embedding(lookup.vocabulary_size(), dim, name=f"{name}_emb")
        encoded.append(emb(lookup(inp)))

    num_inputs = []
    for name in numeric:
        inp = keras.Input(shape=(), dtype="float32", name=name)
        inputs[name] = inp
        num_inputs.append(layers.Reshape((1,))(inp))
    num = layers.Concatenate(name="numeric_concat")(num_inputs)
    norm = layers.Normalization(name="numeric_norm")
    norm.adapt(np.stack([numeric_data[n] for n in numeric], axis=1).astype("float32"))
    encoded.append(norm(num))

    x = layers.Concatenate(name="features")(encoded)
    x = layers.Dense(hidden_units, activation="gelu", name="stem")(x)
    for i in range(residual_blocks):
        x = ResidualBlock(hidden_units, dropout, l2, name=f"res_block_{i}")(x)
    x = layers.LayerNormalization(name="head_norm")(x)
    # Zero-initialised kernel + bias at the mean log-duration: the untrained net predicts
    # the geometric-mean trip for everyone, instead of random values spanning 1 to 200
    # minutes, and the first epoch is spent learning structure rather than a constant.
    log_minutes = layers.Dense(
        1,
        dtype="float32",
        name="log_minutes",
        kernel_initializer="zeros",
        bias_initializer=keras.initializers.Constant(target_log_mean),
    )(x)
    minutes = Exp(name="minutes")(log_minutes)
    return keras.Model(inputs=inputs, outputs=minutes, name="taxieta_duration")


class WarmupCosine(keras.optimizers.schedules.LearningRateSchedule):
    """Linear warm-up then cosine decay to 5% of the peak rate."""

    def __init__(self, peak_lr: float, warmup_steps: int, total_steps: int, floor: float = 0.05):
        self.peak_lr, self.warmup_steps, self.total_steps, self.floor = peak_lr, warmup_steps, total_steps, floor

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warm = tf.cast(max(self.warmup_steps, 1), tf.float32)
        total = tf.cast(max(self.total_steps, 1), tf.float32)
        warm_lr = self.peak_lr * step / warm
        progress = tf.clip_by_value((step - warm) / tf.maximum(total - warm, 1.0), 0.0, 1.0)
        cos_lr = self.peak_lr * (self.floor + (1 - self.floor) * 0.5 * (1 + tf.cos(np.pi * progress)))
        return tf.where(step < warm, warm_lr, cos_lr)

    def get_config(self):
        return {
            "peak_lr": self.peak_lr,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "floor": self.floor,
        }


def compile_model(model: keras.Model, lr_schedule, weight_decay: float, huber_delta: float) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=weight_decay, clipnorm=1.0),
        loss=keras.losses.Huber(delta=huber_delta),
        metrics=[keras.metrics.MeanAbsoluteError(name="mae"), keras.metrics.RootMeanSquaredError(name="rmse")],
        jit_compile="auto",
    )
    return model
