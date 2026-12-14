"""Monthly TaxiETA data DAG.

Airflow owns *data* orchestration: when a new TLC month is published, land it,
validate it, clean it, measure drift, and hand decisions to the agents.
Kubeflow owns *ML* orchestration (training, evaluation, registration).

    wait_for_tlc_file -> process_month -> drift_report -> lifecycle_decision
                              |                                  |
                       (on failure)                    agents up?  no -> retrain_if_drifted
                     data_quality_agent

Heavy steps run in their own pods (KubernetesPodOperator) using the same training
image as Kubeflow, so Airflow workers stay small and dependencies never clash.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta

import requests
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from airflow.providers.http.sensors.http import HttpSensor

try:  # Airflow 3
    from airflow.sdk import dag, task
except ImportError:  # Airflow 2.x
    from airflow.decorators import dag, task

from kubernetes.client import models as k8s

TRAIN_IMAGE = os.environ.get("TAXIETA_TRAIN_IMAGE", "taxietaacr.azurecr.io/taxieta-train:latest")
AGENTS_URL = os.environ.get("TAXIETA_AGENTS_URL", "http://taxieta-agents.agents.svc.cluster.local")
KFP_HOST = os.environ.get("TAXIETA_KFP_HOST", "http://ml-pipeline-ui.kubeflow.svc.cluster.local")

# TLC publishes with a ~2 month lag: the run for logical date 2025-03 processes 2025-01.
MONTH = "{{ macros.ds_format(macros.ds_add(data_interval_start | ds, -59), '%Y-%m-%d', '%Y-%m') }}"

# ADLS Gen2 mounted through the Azure Blob CSI driver (identity-based, no keys).
lake_volume = k8s.V1Volume(
    name="lake", persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(claim_name="taxieta-lake")
)
lake_mount = k8s.V1VolumeMount(name="lake", mount_path="/data")
pod_defaults = dict(
    namespace="airflow",
    image=TRAIN_IMAGE,
    service_account_name="airflow-worker",
    labels={"azure.workload.identity/use": "true"},
    env_vars={"TAXIETA_DATA_DIR": "/data", "TAXIETA_MLFLOW_TRACKING_URI": "http://mlflow.mlops.svc.cluster.local:5000"},
    volumes=[lake_volume],
    volume_mounts=[lake_mount],
    container_resources=k8s.V1ResourceRequirements(
        requests={"cpu": "2", "memory": "6Gi"}, limits={"cpu": "4", "memory": "12Gi"}
    ),
    get_logs=True,
    on_finish_action="delete_succeeded_pod",
)


def _notify_data_quality_agent(context) -> None:
    month = context["ti"].xcom_pull(task_ids="resolve_month")
    requests.post(
        f"{AGENTS_URL}/events/data-quality",
        json={"month": month, "report_path": f"/data/reports/data_quality/{month}.json", "dag_run": context["run_id"]},
        timeout=10,
    )


@dag(
    dag_id="taxieta_monthly",
    schedule="0 6 5 * *",  # 06:00 UTC on the 5th of each month
    start_date=datetime(2025, 1, 1),
    catchup=True,  # backfilling replays 2025 month by month: the demo's drift story
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=10)},
    tags=["taxieta", "data"],
    doc_md=__doc__,
)
def taxieta_monthly():
    @task
    def resolve_month(month: str = MONTH) -> str:
        return month

    month = resolve_month()

    wait_for_file = HttpSensor(
        task_id="wait_for_tlc_file",
        http_conn_id="tlc_cloudfront",  # https://d37ci6vzurychx.cloudfront.net
        endpoint="trip-data/yellow_tripdata_" + MONTH + ".parquet",
        method="HEAD",
        poke_interval=6 * 3600,
        timeout=14 * 24 * 3600,
        mode="reschedule",  # frees the worker slot between pokes
    )

    process = KubernetesPodOperator(
        task_id="process_month",
        name="taxieta-process-month",
        arguments=["taxieta.data.pipeline", "--month", MONTH],
        on_failure_callback=_notify_data_quality_agent,
        retries=0,  # a contract violation will not fix itself on retry
        **pod_defaults,
    )

    drift = KubernetesPodOperator(
        task_id="drift_report",
        name="taxieta-drift",
        arguments=[
            "taxieta.monitoring.drift",
            "--reference-month",
            "{{ macros.ds_format(macros.ds_add(data_interval_start | ds, -90), '%Y-%m-%d', '%Y-%m') }}",
            "--current-month",
            MONTH,
            "--out-dir",
            "/data/reports/drift",
        ],
        do_xcom_push=False,
        **pod_defaults,
    )

    @task
    def lifecycle_decision(month: str) -> str:
        """Hand the drift report to the lifecycle agent; it decides whether to retrain."""
        try:
            resp = requests.post(
                f"{AGENTS_URL}/events/drift",
                json={"month": month, "report_path": f"/data/reports/drift/{month}.json"},
                timeout=600,
            )
            resp.raise_for_status()
            return json.dumps(resp.json())
        except requests.RequestException:
            return json.dumps({"agent_available": False})

    @task
    def retrain_if_drifted(decision: str, month: str) -> str | None:
        """Deterministic fallback when the agent layer is down: retrain on the rule alone."""
        if json.loads(decision).get("agent_available", True):
            return None
        with open(f"/data/reports/drift/{month}.json") as fh:
            if not json.load(fh)["retrain_recommended"]:
                return None
        import kfp

        run = kfp.Client(host=KFP_HOST).create_run_from_pipeline_package(
            "/opt/airflow/dags/repo/pipelines/kubeflow/taxieta_training.yaml",
            arguments={"trigger": f"airflow-fallback-{month}"},
            experiment_name="taxieta",
        )
        return run.run_id

    decision = lifecycle_decision(month)
    month >> wait_for_file >> process >> drift >> decision
    retrain_if_drifted(decision, month)


taxieta_monthly()
