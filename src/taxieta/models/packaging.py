"""Export and packaging.

Two artifacts come out of every training run:
1. A TensorFlow SavedModel with an explicit `serving_default` signature: this is
   what TF Serving loads on AKS. Its inputs are already-engineered features.
2. An MLflow pyfunc that bundles FeatureBuilder state + the SavedModel: this takes
   CLEAN trips (not features) and is what batch scoring, the registry and the
   agents use. One registered object, end-to-end reproducible.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from mlflow.pyfunc import PythonModel


def export_saved_model(
    model: keras.Model, path: str | Path, categorical: Sequence[str], numeric: Sequence[str]
) -> Path:
    path = Path(path)
    spec = {c: tf.TensorSpec([None], tf.string, name=c) for c in categorical}
    spec |= {c: tf.TensorSpec([None], tf.float32, name=c) for c in numeric}

    archive = keras.export.ExportArchive()
    archive.track(model)

    def serve(features):
        return {"duration_min": model(features, training=False)}

    archive.add_endpoint(name="serving_default", fn=serve, input_signature=[spec])
    archive.write_out(str(path), verbose=False)
    return path


class TaxiEtaPyfunc(PythonModel):
    """Clean trips in, minutes out. Used for batch scoring and champion/challenger comparisons."""

    def load_context(self, context):
        import json

        from taxieta.features import FeatureBuilder

        self.fb = FeatureBuilder.load(context.artifacts["features"])
        self.sm = tf.saved_model.load(context.artifacts["saved_model"])
        self.fn = self.sm.signatures["serving_default"]
        # The feature list travels with the model, not with whatever config is on disk at load time.
        spec = json.loads(Path(context.artifacts["feature_spec"]).read_text())
        self.categorical, self.numeric = spec["categorical"], spec["numeric"]

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        x = self.fb.transform(model_input)
        inputs = {c: tf.constant(x[c].astype(str).to_numpy()) for c in self.categorical}
        inputs |= {c: tf.constant(x[c].to_numpy(dtype=np.float32)) for c in self.numeric}
        return self.fn(**inputs)["duration_min"].numpy()
