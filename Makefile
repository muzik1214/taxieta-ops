# TaxiETA Ops - common tasks. Windows: run from WSL2 or Git Bash.
PY ?= python
export PYTHONPATH := src
export TF_CPP_MIN_LOG_LEVEL := 2
export MLFLOW_DISABLE_TELEMETRY := true

.PHONY: help install lint test test-all train-synthetic fetch-model serve up down drift-demo agent-demo \
        pipeline-compile benchmark tf-plan platform clean

help:            ## Show targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

install:         ## Install all extras for development
	uv pip install -e ".[train,serve,monitor,agents,dev]" || pip install -e ".[train,serve,monitor,agents,dev]"
	pre-commit install

lint:            ## Ruff + mypy
	ruff check src tests pipelines scripts && ruff format --check src tests pipelines scripts && mypy

test:            ## Fast tests
	pytest -m "not slow"

test-all:        ## All tests incl. end-to-end training
	pytest

data:            ## Download TLC months listed in configs/params.yaml and build silver
	$(PY) -c "from taxieta.config import load_params as p; print(' '.join(p()['data']['train_months']+p()['data']['holdout_months']))" \
	  | tr ' ' '\n' | xargs -I{} $(PY) -m taxieta.data.pipeline --month {}

train-synthetic: ## Train on synthetic TLC-shaped data (no download)
	$(PY) -m taxieta.models.train --synthetic --epochs 8

train:           ## Train on data/silver
	$(PY) -m taxieta.models.train

fetch-model:     ## Pull the champion from MLflow into artifacts/serving
	$(PY) -m taxieta.serving.fetch_model

serve:           ## Run the API in-process (no TF Serving needed)
	TAXIETA_SERVING_BACKEND=local uvicorn taxieta.serving.app:app --port 8080 --reload

up:              ## Local platform: MLflow, TF Serving, API, Prometheus, Grafana
	docker compose up --build -d

down:
	docker compose down

drift-demo:      ## Replay the January 2025 congestion-pricing drift on synthetic data
	$(PY) -m taxieta.monitoring.drift --reference-month 2024-12 --current-month 2025-01 --synthetic

agent-demo:      ## Run the lifecycle agent on the January 2025 drift report (dry run: no PR)
	$(PY) -m taxieta.agents.cli lifecycle --month 2025-01

pipeline-compile: ## Compile the Kubeflow pipeline to YAML
	$(PY) pipelines/kubeflow/pipeline.py

benchmark:       ## Reproduce the numbers in docs/OPTIMIZATION.md
	$(PY) scripts/optimization/run_all.py

tf-plan:         ## Terraform plan (needs infra/terraform/backend.hcl and terraform.tfvars)
	terraform -chdir=infra/terraform init -backend-config=backend.hcl && terraform -chdir=infra/terraform plan

platform:        ## Install MLflow, Airflow, Kubeflow Pipelines, monitoring on AKS
	scripts/install_platform.sh

clean:
	rm -rf mlruns mlflow.db artifacts reports .pytest_cache .mypy_cache
