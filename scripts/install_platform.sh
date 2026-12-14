#!/usr/bin/env bash
# Install shared platform services on the AKS cluster created by Terraform.
# Usage: scripts/install_platform.sh   (run after `terraform apply` and `az aks get-credentials`)
set -euo pipefail
cd "$(dirname "$0")/.."

TF="terraform -chdir=infra/terraform"
STORAGE=$($TF output -raw storage_account)
PG=$($TF output -raw postgres_fqdn)
KV=$($TF output -raw key_vault_name)
WL_IDS=$($TF output -json workload_client_ids)
id() { echo "$WL_IDS" | python3 -c "import json,sys;print(json.load(sys.stdin)['$1'])"; }

helm repo add ingress-nginx https://kubernetes.github.io/ingress-nginx
helm repo add community-charts https://community-charts.github.io/helm-charts
helm repo add apache-airflow https://airflow.apache.org
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update

helm upgrade --install ingress-nginx ingress-nginx/ingress-nginx -n ingress-nginx --create-namespace --wait

helm upgrade --install mlflow community-charts/mlflow -n mlops --create-namespace \
  -f deploy/platform/mlflow-values.yaml \
  --set backendStore.postgres.host="$PG" \
  --set artifactRoot.azureBlob.storageAccount="$STORAGE" \
  --set serviceAccount.annotations."azure\.workload\.identity/client-id"="$(id mlflow)" --wait

helm upgrade --install airflow apache-airflow/airflow -n airflow --create-namespace \
  -f deploy/platform/airflow-values.yaml \
  --set workers.serviceAccount.annotations."azure\.workload\.identity/client-id"="$(id airflow-worker)" --wait

# Kubeflow Pipelines, standalone (pin the version you test with).
KFP_VERSION=${KFP_VERSION:-2.4.0}
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$KFP_VERSION"
kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=$KFP_VERSION"

helm upgrade --install monitoring prometheus-community/kube-prometheus-stack -n monitoring --create-namespace \
  -f deploy/platform/monitoring-values.yaml --wait

# Shared data lake volume (ADLS Gen2 via Blob CSI, identity-based) for Airflow and Kubeflow pods.
for ns in airflow kubeflow; do
  sed "s/__STORAGE__/$STORAGE/; s/__NAMESPACE__/$ns/" deploy/platform/lake-pvc.yaml | kubectl apply -f -
done
echo "Platform ready. Key Vault: $KV"
