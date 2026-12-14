"""Inference backends behind one interface.

* TFServingBackend - production: calls TF Serving's REST API inside the cluster.
* LocalBackend     - dev/tests: loads the same SavedModel in-process.
Both receive engineered features in TF Serving's columnar "inputs" format.
"""

from __future__ import annotations

from typing import Protocol

import httpx
import numpy as np


class Backend(Protocol):
    name: str

    async def predict(self, inputs: dict[str, list]) -> np.ndarray: ...


class TFServingBackend:
    name = "tfserving"

    def __init__(self, url: str, timeout_s: float = 2.0):
        self.url = url
        self.client = httpx.AsyncClient(timeout=timeout_s)

    async def predict(self, inputs: dict[str, list]) -> np.ndarray:
        resp = await self.client.post(self.url, json={"signature_name": "serving_default", "inputs": inputs})
        resp.raise_for_status()
        out = resp.json()["outputs"]
        return np.asarray(out["duration_min"] if isinstance(out, dict) else out, dtype=np.float32)


class LocalBackend:
    name = "local"

    def __init__(self, saved_model_dir: str):
        import tensorflow as tf

        self.tf = tf
        self.fn = tf.saved_model.load(saved_model_dir).signatures["serving_default"]

    async def predict(self, inputs: dict[str, list]) -> np.ndarray:
        tf = self.tf
        tensors = {
            k: tf.constant(v, dtype=tf.string if isinstance(v[0], str) else tf.float32) for k, v in inputs.items()
        }
        return self.fn(**tensors)["duration_min"].numpy()
