# Platform services on AKS

Installed once per cluster by `make platform` (see `scripts/install_platform.sh`).

| Service | Namespace | Source | Values |
| --- | --- | --- | --- |
| ingress-nginx | ingress-nginx | `ingress-nginx/ingress-nginx` Helm chart | defaults |
| MLflow tracking server | mlops | `community-charts/mlflow` Helm chart | `mlflow-values.yaml` |
| Airflow | airflow | `apache-airflow/airflow` Helm chart | `airflow-values.yaml` |
| Kubeflow Pipelines (standalone) | kubeflow | `kubeflow/pipelines` kustomize manifests | upstream `env/platform-agnostic` |
| kube-prometheus-stack | monitoring | `prometheus-community/kube-prometheus-stack` | `monitoring-values.yaml` |
