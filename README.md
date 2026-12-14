# TaxiETA Ops

**Production-grade MLOps on Azure, with AI agents in the model lifecycle.**

TaxiETA predicts how long a New York yellow-taxi trip will take. The model is deliberately simple; the project is about everything around it: a monthly data pipeline, a tuned TensorFlow model with a reproducible training pipeline, a model registry with champion/challenger releases, containerised serving on Kubernetes, CI/CD, drift monitoring, and LangGraph agents that read drift reports, retrain, and propose promotions for a human to approve.

| Area | What is implemented |
| --- | --- |
| Cloud and IaC | Terraform for AKS, ACR, ADLS Gen2, Key Vault, PostgreSQL, Log Analytics; Workload Identity; GitHub OIDC (no stored secrets) |
| Data | Monthly NYC TLC Parquet files, pandera contracts, vectorised pandas/NumPy cleaning and feature engineering |
| Orchestration | Airflow (data, monthly) and Kubeflow Pipelines (training), each doing the job it is best at |
| Deep learning | TensorFlow/Keras: in-graph preprocessing, embeddings, residual MLP, Huber loss on a log head, warm-up cosine AdamW, measured input-pipeline and training optimisations |
| Lifecycle | MLflow tracking, registry aliases (`champion`, `challenger`, `previous`), models-from-code packaging, prompt registry, LLM tracing |
| Serving | FastAPI gateway + TF Serving sidecar, Docker, Helm, HPA, PDB, canary ingress, Prometheus metrics |
| Monitoring | Prediction logging, Evidently drift reports, NumPy PSI, champion performance checks |
| CI/CD | GitHub Actions: lint, type-check, tests, image scans, secret scan, staged deploy, approval gate, model promotion by PR |
| Agentic AI | LangGraph agents on open Hugging Face models: lifecycle, data quality, incident response, RAG ops copilot; guardrails and offline evals |

## Architecture

```mermaid
flowchart LR
    TLC[(NYC TLC<br/>monthly Parquet)] --> AF
    subgraph AKS[AKS cluster]
        AF[Airflow<br/>ingest, validate,<br/>clean, drift] --> LAKE[(ADLS Gen2<br/>bronze / silver / reports)]
        LAKE --> KFP[Kubeflow Pipelines<br/>train, evaluate, register]
        KFP --> MLF[MLflow<br/>tracking + registry]
        MLF -->|champion alias| API[FastAPI gateway<br/>+ TF Serving]
        API --> MON[Prometheus / Grafana<br/>prediction logs]
        MON --> AG[LangGraph agents<br/>lifecycle, data quality,<br/>incident, copilot]
        AF -->|drift report| AG
        AG -->|trigger retrain| KFP
    end
    AG -->|promotion / rollback PR| GH[GitHub]
    GH -->|CI/CD, approval gate| AKS
    HF[Hugging Face<br/>open LLM] <--> AG
```

Agents never change production directly: promotions and rollbacks are pull requests that pass the same CI/CD approval gate as code.

## Quickstart (local, no Azure, no downloads)

```bash
git clone https://github.com/muzik1214/taxieta-ops.git && cd taxieta-ops
uv venv -p 3.12 && source .venv/bin/activate      # Windows: use WSL2
make install                                       # all extras + pre-commit hooks

make test                 # 49 fast tests
make train-synthetic      # train baseline + TF model on synthetic TLC-shaped data, register in MLflow
make fetch-model          # pull the champion into artifacts/serving
make serve                # FastAPI on :8080 (in-process TensorFlow)
make drift-demo           # replay the January 2025 congestion-pricing drift
TAXIETA_LLM_PROVIDER=fake make agent-demo         # run the lifecycle agent offline (dry run)
mlflow ui --backend-store-uri sqlite:///mlflow.db # inspect runs, models, traces
```

```bash
curl -s localhost:8080/predict -H 'content-type: application/json' -d '{"trips":[{
  "pickup_datetime":"2024-01-15T08:30:00","pu_location_id":132,"do_location_id":161,
  "trip_distance":17.2,"passenger_count":1}]}'
```

With real data: `make data` downloads the months in `configs/params.yaml` and builds the silver layer; then `make train`. With a Hugging Face token in `.env`, `make agent-demo` uses a real open model.

## Documentation

| Document | What it covers |
| --- | --- |
| [Implementation guide](docs/IMPLEMENTATION_GUIDE.md) | Every tool: why it was chosen, how it is used, code walkthroughs, local and Azure runbooks |
| [Optimization](docs/OPTIMIZATION.md) | How the TensorFlow model was built, optimised and tested, with measured results |
| [Runbooks](docs/runbooks/) | Drift and retraining, rollback, deploying to Azure |

## Repository map

```
configs/params.yaml        single source of truth for pipeline parameters
src/taxieta/
  data/                    download, pandera contracts, cleaning, synthetic data, monthly job
  features/                FeatureBuilder (shared by training and serving), vectorised geo
  models/                  Keras model, tf.data, baseline, training, export, MLflow pyfunc
  serving/                 FastAPI gateway, TF Serving / local backends, model fetcher
  monitoring/              Evidently + PSI drift, performance checks
  agents/                  LangGraph graphs, tools, prompts, LLM factory, evals, service
  registry.py              champion / challenger / rollback
pipelines/airflow/         monthly DAG
pipelines/kubeflow/        training pipeline (+ compiled YAML)
infra/terraform/           Azure infrastructure
deploy/                    Helm chart, platform values, model release file, monitoring config
docker/                    api, train, agents images
.github/workflows/         ci, cd, promote-model, agent-evals
scripts/                   smoke test, canary check, platform install, benchmarks
tests/                     unit, integration, agent eval cases
```

## License

MIT
