"""Kubeflow Pipelines (v2) training pipeline.

    validate_data -> train (baseline + TF) -> compare_champion -> [register challenger]

Every component runs the project's training image, so the code that runs in the
pipeline is byte-for-byte the code that CI tested. Compile with:

    python pipelines/kubeflow/pipeline.py   # writes taxieta_training.yaml
"""

import os
from pathlib import Path

from kfp import compiler, dsl, kubernetes

TRAIN_IMAGE = os.environ.get("TAXIETA_TRAIN_IMAGE", "taxietaacr.azurecr.io/taxieta-train:latest")
MLFLOW_URI = "http://mlflow.mlops.svc.cluster.local:5000"


@dsl.component(base_image=TRAIN_IMAGE)
def validate_data(min_months: int) -> int:
    """Fail fast if the silver layer is not ready for training."""
    from pathlib import Path

    months = sorted(Path("/data/silver").glob("*.parquet"))
    if len(months) < min_months:
        raise RuntimeError(f"only {len(months)} silver months, need {min_months}")
    return len(months)


@dsl.component(base_image=TRAIN_IMAGE)
def train(epochs: int, trigger: str, metrics: dsl.Output[dsl.Metrics]) -> str:
    import json
    from pathlib import Path

    from taxieta.models.train import run_training

    out = run_training(
        silver_dir=Path("/data/silver"), epochs=epochs or None, register=False, tags={"trigger": trigger}
    )
    for k, v in out["tensorflow"].items():
        metrics.log_metric(f"tf_{k}", v)
    for k, v in out["baseline"].items():
        metrics.log_metric(f"baseline_{k}", v)
    return json.dumps(out, default=str)


@dsl.component(base_image=TRAIN_IMAGE)
def register_if_better(train_summary: str) -> str:
    """Register as challenger only when it beats the GBM baseline; promotion is a separate, gated step."""
    import json

    from taxieta.registry import register_challenger

    s = json.loads(train_summary)
    if not s["beats_baseline"]:
        return "rejected: did not beat baseline"
    return register_challenger(s["model_uri"], s["run_id"])


@dsl.pipeline(name="taxieta-training", description="Train, evaluate and register the TaxiETA model")
def taxieta_training(epochs: int = 0, min_months: int = 6, trigger: str = "manual"):
    v = validate_data(min_months=min_months)
    t = train(epochs=epochs, trigger=trigger).after(v)
    t.set_cpu_request("4").set_memory_request("16Gi").set_cpu_limit("8").set_memory_limit("24Gi")
    r = register_if_better(train_summary=t.outputs["Output"])

    for step in (v, t, r):
        step.set_env_variable("TAXIETA_MLFLOW_TRACKING_URI", MLFLOW_URI)
        step.set_env_variable("TAXIETA_DATA_DIR", "/data")
        step.set_caching_options(False)
        kubernetes.mount_pvc(step, pvc_name="taxieta-lake", mount_path="/data")
        kubernetes.add_pod_label(step, "azure.workload.identity/use", "true")


if __name__ == "__main__":
    out = Path(__file__).with_name("taxieta_training.yaml")
    compiler.Compiler().compile(taxieta_training, str(out))
    print(f"compiled {out}")
