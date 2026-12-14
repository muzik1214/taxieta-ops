"""MLflow "models from code" entry point.

MLflow logs this file instead of pickling a Python object, which avoids
serialising TensorFlow state and makes the packaged model human-readable.
"""

import mlflow

from taxieta.models.packaging import TaxiEtaPyfunc

mlflow.models.set_model(TaxiEtaPyfunc())
