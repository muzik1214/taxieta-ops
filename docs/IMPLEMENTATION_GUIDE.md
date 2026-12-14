# TaxiETA Ops: Implementation Guide

This guide explains every tool in the project: **which** tool, **why** it was chosen over the alternatives, **how** it is used, and the code that does it. It ends with an end-to-end walkthrough you can run locally, the steps to deploy on Azure, and an honest verification status.

The TensorFlow model itself (architecture, optimisation and testing) has its own document: [OPTIMIZATION.md](OPTIMIZATION.md).

**Contents**

1. [The problem and the data](#1-the-problem-and-the-data)
2. [Architecture](#2-architecture)
3. [Tool catalogue](#3-tool-catalogue)
4. [Infrastructure: Terraform on Azure](#4-infrastructure-terraform-on-azure)
5. [Data contracts: pandera](#5-data-contracts-pandera)
6. [Cleaning and feature engineering: pandas and NumPy](#6-cleaning-and-feature-engineering-pandas-and-numpy)
7. [Data orchestration: Airflow](#7-data-orchestration-airflow)
8. [Training: TensorFlow, LightGBM baseline, MLflow tracking](#8-training-tensorflow-lightgbm-baseline-mlflow-tracking)
9. [Model registry and packaging: MLflow](#9-model-registry-and-packaging-mlflow)
10. [ML orchestration: Kubeflow Pipelines](#10-ml-orchestration-kubeflow-pipelines)
11. [Serving: FastAPI, TF Serving, Docker, Kubernetes, Helm](#11-serving-fastapi-tf-serving-docker-kubernetes-helm)
12. [Monitoring: Prometheus, Grafana, Evidently, PSI](#12-monitoring-prometheus-grafana-evidently-psi)
13. [CI/CD: GitHub Actions](#13-cicd-github-actions)
14. [Agentic AI: LangGraph and Hugging Face](#14-agentic-ai-langgraph-and-hugging-face)
15. [End-to-end walkthrough](#15-end-to-end-walkthrough)
16. [Deploying to Azure](#16-deploying-to-azure)
17. [Testing strategy](#17-testing-strategy)
18. [Design decisions and trade-offs](#18-design-decisions-and-trade-offs)
19. [Verification status](#19-verification-status)

---

## 1. The problem and the data

**Task:** predict the duration in minutes of a yellow-taxi trip from its pickup time, pickup and dropoff zones, metered distance, passenger count and vendor. It is a regression problem with an easy-to-explain target, which keeps attention on the engineering.

**Data:** [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). One Parquet file per month, roughly 3 million yellow-taxi trips each, published with about a two-month lag. Plus the taxi-zone lookup table and shapefile (263 zones).

Why this dataset carries an MLOps demo:

* **It refreshes monthly**, which justifies scheduled ingestion, drift monitoring and continuous training.
* **It contains a real drift event.** Congestion pricing started in January 2025, adding a `cbd_congestion_fee` column and changing traffic in Manhattan's core. Replaying 2024 into 2025 exercises schema-change detection, drift detection and an agent-driven retrain on real data.
* **It is messy in useful ways:** refunds with negative fares, zero-distance trips, multi-day "trips", timestamps outside the file's month and unknown zones 264/265.

**Synthetic data.** `taxieta.data.synthetic.make_trips` generates trips with the exact TLC schema, the same defects, and an optional congestion-pricing shift. Tests, CI and the offline demo use it, so nothing in the repo needs a multi-gigabyte download to run. All numbers in the walkthrough below come from synthetic data; rerun on real data with `make data && make train`.

---

## 2. Architecture

```mermaid
flowchart TB
    subgraph Azure
      subgraph AKS["AKS (namespaces: airflow, kubeflow, mlops, taxieta, agents, monitoring)"]
        AF[Airflow DAG<br/>monthly] -->|KubernetesPodOperator| JOB[process_month<br/>drift_report]
        JOB --> LAKE[(ADLS Gen2 via Blob CSI<br/>bronze / silver / reports)]
        AF -->|POST /events/drift| AG[Agent service<br/>LangGraph]
        AG -->|submit run| KFP[Kubeflow Pipelines<br/>validate, train, register]
        KFP --> MLF[MLflow server<br/>Postgres + Blob artifacts]
        MLF -->|init container pulls @champion| POD
        subgraph POD[taxieta-api pod]
          GW[FastAPI gateway] -->|localhost REST| TFS[TF Serving]
        end
        POD --> PROM[Prometheus / Grafana]
        PROM -->|Alertmanager webhook| AG
      end
      ACR[(ACR)] --> AKS
      KV[(Key Vault)] --> AKS
      PG[(PostgreSQL)] --> MLF
    end
    AG -->|PR: deploy/model-release.yaml| GH[GitHub]
    GH -->|Actions: CI, CD, promote-model<br/>OIDC, prod approval gate| AKS
    HF[Hugging Face Inference<br/>or vLLM on spot GPU] <--> AG
```

**One job per tool.** Airflow owns *data* orchestration (time-based schedules, sensors, backfills). Kubeflow owns *ML* orchestration (containerised training steps, artefact lineage, metrics UI). MLflow owns *model state* (experiments, versions, aliases). GitHub owns *change control* (every production change is a reviewed commit). Agents own *judgement* at decision points, but can only act through a pull request or a training run.

---

## 3. Tool catalogue

| Tool | Role here | Why this tool | Alternatives considered | Where |
| --- | --- | --- | --- | --- |
| Terraform | All Azure infrastructure | Declarative, reviewable plans, huge Azure provider coverage, portable skill across clouds | Bicep (Azure-only), Pulumi | `infra/terraform/` |
| AKS | Runs every service | One platform for Airflow, Kubeflow, MLflow, API and agents; autoscaling and spot GPU pools | Azure ML managed endpoints (less to show), Container Apps (no KFP) | `infra/terraform/aks.tf` |
| ADLS Gen2 | Data lake + artefacts | Cheap, hierarchical namespace, identity-only access, mounts into pods with the Blob CSI driver | Azure Files, Databricks | `storage.tf`, `deploy/platform/lake-pvc.yaml` |
| Workload Identity + OIDC | Auth for pods and GitHub | No secrets in YAML or in GitHub; short-lived tokens | Service principal secrets | `identity.tf` |
| pandas / NumPy | Cleaning and features | Required skill; vectorised code is fast enough for 3M rows a month on one pod | Spark (overkill at this size), Polars | `src/taxieta/data`, `features` |
| pandera | Data contracts | Schemas as code, lazy validation that reports every failure, pandas-native | Great Expectations (heavier) | `data/schemas.py` |
| Airflow | Monthly data DAG | Best-in-class for time-based schedules, sensors, catch-up/backfill | ADF (its managed Airflow stopped taking new instances on 1 Jan 2026), Prefect | `pipelines/airflow/` |
| TensorFlow / Keras | The model | Required skill; in-graph preprocessing and SavedModel make serving consistent | PyTorch | `models/model.py` |
| LightGBM | Baseline | A strong tabular baseline every deep model must beat | XGBoost | `models/baseline.py` |
| MLflow | Tracking, registry, prompts, LLM traces | One system of record for models *and* agents; open source; aliases for champion/challenger | Azure ML registry, W&B | `models/train.py`, `registry.py` |
| Kubeflow Pipelines | Training pipeline | Kubernetes-native, containerised steps, lineage and metrics UI | Azure ML pipelines, Airflow-only | `pipelines/kubeflow/` |
| TF Serving | Inference | Purpose-built, batched, versioned model loading, Prometheus metrics | Triton, in-process TF | Helm chart sidecar |
| FastAPI | API gateway | Typed contracts (Pydantic), async, OpenAPI docs; hosts the shared feature code | Flask, BentoML | `serving/app.py` |
| Docker | Images | Multi-stage, non-root, small API image without TensorFlow | Buildpacks | `docker/` |
| Helm | Kubernetes packaging | Templated releases, one chart for prod and canary | Kustomize | `deploy/helm/taxieta-api` |
| Prometheus / Grafana | Ops metrics | Kubernetes standard; Alertmanager can call the agents | Azure Monitor only | `deploy/monitoring`, `platform/monitoring-values.yaml` |
| Evidently | Drift reports | Statistical tests per column plus a shareable HTML report | NannyML, whylogs | `monitoring/drift.py` |
| GitHub Actions | CI/CD | Lives next to the code, OIDC to Azure, environments with required reviewers | Azure DevOps | `.github/workflows/` |
| LangGraph | Agent orchestration | Explicit graphs with typed state: testable, deterministic around the LLM | Plain LangChain agents, CrewAI | `src/taxieta/agents/` |
| Hugging Face | LLMs and embeddings | Open models, no vendor lock-in; Inference Providers needs no GPU; same model self-hostable with vLLM | Azure OpenAI (not available for this project) | `agents/llm.py`, `retrieval.py` |

---

## 4. Infrastructure: Terraform on Azure

**Why.** Every Azure resource is code. A reviewer can read a plan before anything changes, the environment can be torn down and rebuilt in one command, and nothing depends on clicks in the portal.

**What gets created** (`infra/terraform/`):

| File | Resources |
| --- | --- |
| `main.tf` | Resource group, Log Analytics workspace |
| `aks.tf` | AKS with a system pool, an autoscaling user pool, an optional spot GPU pool that scales to zero; AcrPull for the kubelet |
| `storage.tf` | ADLS Gen2 account (`is_hns_enabled`, shared keys disabled) with `lake`, `mlflow`, `predictions` containers; ACR |
| `identity.tf` | One managed identity per workload, federated with its Kubernetes service account; a GitHub identity federated with this repo's `staging`, `prod` and `main` |
| `keyvault_postgres.tf` | Key Vault (RBAC mode), PostgreSQL Flexible Server (burstable) with `mlflow` and `airflow` databases, generated password stored in Key Vault |

**How identity works.** No pod or workflow holds a long-lived secret.

```hcl
# infra/terraform/identity.tf (excerpt)
resource "azurerm_federated_identity_credential" "wl" {
  for_each  = local.workloads
  parent_id = azurerm_user_assigned_identity.wl[each.key].id
  audience  = ["api://AzureADTokenExchange"]
  issuer    = azurerm_kubernetes_cluster.aks.oidc_issuer_url
  subject   = "system:serviceaccount:${each.value.namespace}:${each.value.sa}"
}

resource "azurerm_federated_identity_credential" "github" {
  for_each = toset(["environment:staging", "environment:prod", "ref:refs/heads/main"])
  issuer   = "https://token.actions.githubusercontent.com"
  subject  = "repo:${var.github_repository}:${each.key}"
  # ...
}
```

A pod labelled `azure.workload.identity/use: "true"` with service account `mlflow` in namespace `mlops` receives an Entra ID token for the `mlflow` identity, which has *Storage Blob Data Contributor* on the lake and nothing else. GitHub Actions gets a token only when a job runs on `main` or in the `staging`/`prod` environments of this repository, so a pull request from a fork can never obtain Azure credentials.

**State.** The `azurerm` backend keeps state in a separate storage account (`backend.hcl.example`); `terraform.tfvars` and `backend.hcl` are git-ignored because this is a public repository.

**Cost controls.** Small burstable PostgreSQL, a one-node system pool, user pool autoscaling from 1 node, GPU pool off by default and at zero nodes when on, `az aks stop` when not demoing.

---

## 5. Data contracts: pandera

**Why.** The most expensive ML bugs are silent: a column is renamed upstream, a unit changes, and the model trains happily on garbage. Contracts make those failures loud and *explainable*.

**How.** Two schemas in `src/taxieta/data/schemas.py`:

* `RAW_SCHEMA` is permissive about values but strict about columns and types. It catches layout changes.
* `CLEAN_SCHEMA` is strict about values (durations 1 to 180 minutes, speeds under 80 mph). It is the promise cleaning makes to training.

```python
CLEAN_SCHEMA = DataFrameSchema(
    {
        "passenger_count": Column(float, Check.in_range(1, 6)),
        "trip_distance": Column(float, Check.in_range(0.05, 100)),
        "duration_min": Column(float, Check.in_range(1, 180)),
        # ...
    },
    checks=[pa.Check(lambda df: (df["trip_distance"] / (df["duration_min"] / 60)) <= 80,
                     name="speed_below_80mph", element_wise=False)],
)
```

`schema_diff()` compares a month's columns with the expected layout and knows that `cbd_congestion_fee` is an *optional* column introduced in January 2025. Its output goes into the data-quality report that the data-quality agent reads.

`process_month` (`src/taxieta/data/pipeline.py`) validates lazily, so one run lists every failure, writes `reports/data_quality/<month>.json`, and exits with code 2 on a contract violation. Airflow treats that as a failed task and calls the data-quality agent.

---

## 6. Cleaning and feature engineering: pandas and NumPy

### 6.1 Cleaning (`src/taxieta/data/clean.py`)

Design rules:

1. **Read less.** pyarrow reads only the nine needed columns, then `downcast()` converts float64 to float32 and shrinks integers (36 MB to 24 MB per 200k rows).
2. **Vectorise everything.** Every rule is a boolean mask; there is no row-wise `apply`.
3. **Name and count every rule.** Counts are attributed to the first rule that drops a row, so they add up to the total, which makes the report trustworthy.

```python
rules: dict[str, np.ndarray] = {
    "pickup_outside_month": (pickup.dt.to_period("M") != period).to_numpy(),
    "duration_out_of_range": ~((duration >= cfg["min_duration_min"]) & (duration <= cfg["max_duration_min"])),
    "distance_out_of_range": ~((distance >= cfg["min_distance_mi"]) & (distance <= cfg["max_distance_mi"])),
    "negative_fare": (df["fare_amount"].to_numpy() < cfg["min_fare_usd"]),
    "unknown_zone": np.isin(df["PULocationID"], UNKNOWN_ZONES) | np.isin(df["DOLocationID"], UNKNOWN_ZONES),
    "impossible_speed": speed > cfg["max_speed_mph"],
}
keep = np.ones(len(df), dtype=bool)
for name, bad in rules.items():
    report.dropped[name] = int((keep & bad).sum())
    keep &= ~bad
```

All thresholds live in `configs/params.yaml`, so changing a rule is a reviewed one-line PR (which is exactly what the data-quality agent proposes).

Missing `passenger_count` (around 2% of real rows) is imputed with 1, the mode and the median, rather than dropping otherwise valid trips.

### 6.2 Feature engineering (`src/taxieta/features/build.py`)

`FeatureBuilder` is a fit/transform object, and it is the single most important piece of MLOps hygiene in the project: **the API calls the exact same `transform` that training used**, so there is no training/serving skew.

| Feature | How | Why |
| --- | --- | --- |
| `hour_sin`, `hour_cos`, `dow_*`, `month_*` | `sin/cos(2πx/period)` | 23:59 and 00:01 are neighbours, not 24 apart |
| `is_rush_hour`, `is_weekend`, `is_holiday` | Boolean masks; `USFederalHolidayCalendar` | Traffic regimes |
| `is_airport_trip` | Zones 1, 132, 138 | Airport trips behave differently |
| `pu_borough`, `do_borough` | Map via the zone table | Coarse geography for sparse zones |
| `centroid_distance_mi` | Vectorised haversine between zone centroids | Straight-line distance complements metered distance |
| `log_trip_distance` | `log1p` | Right-skewed distances |
| `zone_pair_te` | Smoothed mean log-duration per (pickup, dropoff) pair | Captures route-specific speed |

The target encoding is fitted **only on the training window** and smoothed toward the global mean so rare pairs do not memorise a handful of trips:

```python
# smoothed = (n * pair_mean + m * global_mean) / (n + m)
stats = pd.DataFrame({"pair": pair, "y": y}).groupby("pair", sort=False)["y"].agg(["sum", "count"])
smoothed = (stats["sum"] + m * self.global_mean_) / (stats["count"] + m)
```

The haversine runs as one NumPy expression over whole columns; on 100k rows it takes about 4 ms against about 2.1 s for a row-wise `apply` (measured in [OPTIMIZATION.md](OPTIMIZATION.md#1-data-preparation-pandas-and-numpy)).

`FeatureBuilder.save()` writes a single self-contained JSON file (learned statistics plus the zone table) that travels with the model in MLflow and is loaded by the API.

---

## 7. Data orchestration: Airflow

**Why Airflow for data.** The data side is about *time*: wait for TLC to publish, process a month, backfill a year. Airflow's sensors, schedules, `catchup` and retries are built for that.

**How** (`pipelines/airflow/dags/taxieta_monthly.py`):

```mermaid
flowchart LR
    R[resolve_month] --> W[wait_for_tlc_file<br/>HttpSensor, reschedule mode]
    W --> P[process_month<br/>KubernetesPodOperator]
    P --> D[drift_report<br/>KubernetesPodOperator]
    D --> L[lifecycle_decision<br/>POST to agents]
    L --> F[retrain_if_drifted<br/>fallback if agents are down]
    P -. on failure .-> Q[data-quality agent]
```

Key choices:

* **Runs on the 5th of each month, processing the month two months back** (TLC's publishing lag), via a templated `MONTH`.
* **`catchup=True`** from January 2025: unpausing the DAG replays 2025 month by month, which is the demo's drift story.
* **Heavy steps run in their own pods** with the training image (`KubernetesPodOperator`), so Airflow workers stay light and never share Python dependencies with TensorFlow.
* **The sensor uses `mode="reschedule"`**: it frees its worker slot between six-hourly checks.
* **`process_month` has `retries=0`**: a contract violation does not fix itself, so instead the failure callback posts to the data-quality agent.
* **The agent is in the loop but not a single point of failure**: if the agent service is unreachable, `retrain_if_drifted` falls back to the rule in the drift report and submits the Kubeflow run itself.

The ADLS lake is mounted into those pods at `/data` through the Azure Blob CSI driver with Workload Identity (`deploy/platform/lake-pvc.yaml`), so the same code that reads `data/silver` on a laptop reads the lake in the cluster.

---

## 8. Training: TensorFlow, LightGBM baseline, MLflow tracking

`src/taxieta/models/train.py::run_training` is the one training entry point. The CLI, Kubeflow and the lifecycle agent's local mode all call it.

1. **Time-based split.** The most recent month is the holdout (or the months in `params.yaml`); validation is the latest 10% of the training window. Never a random split: the model is always evaluated on the future, as in production.
2. **Features** are fitted on the training window only.
3. **Baseline first.** A LightGBM model with a Huber objective is trained on the same features. The TensorFlow model is only registered if it is within 2% of the baseline or better.
4. **TensorFlow model.** Built and trained under a `tf.distribute` strategy, with seeds, precision policy and GPU memory growth set in one place:

```python
def configure_runtime(cfg):
    keras.utils.set_random_seed(cfg["seed"])
    gpus = tf.config.list_physical_devices("GPU")
    use_mp = cfg["mixed_precision"] is True or (cfg["mixed_precision"] == "auto" and bool(gpus))
    keras.mixed_precision.set_global_policy("mixed_float16" if use_mp else "float32")
    return tf.distribute.MirroredStrategy() if len(gpus) > 1 else tf.distribute.get_strategy()
```

5. **Everything is logged to MLflow:** parameters, git SHA, data source, per-epoch metrics and learning rate (custom `MlflowEpochLogger` callback), baseline and holdout metrics, MAE per borough as an MLflow table, cleaning reports, optional TensorBoard profile, the SavedModel and the pyfunc model.

The model architecture and every optimisation decision are in [OPTIMIZATION.md](OPTIMIZATION.md).

---

## 9. Model registry and packaging: MLflow

### 9.1 Two artefacts per run

`src/taxieta/models/packaging.py` produces:

1. **A TensorFlow SavedModel** with an explicit `serving_default` signature (via `keras.export.ExportArchive`). TF Serving loads this. Its inputs are engineered features, and its preprocessing layers (vocabularies, normalisation) are inside the graph.
2. **An MLflow pyfunc model** that bundles the FeatureBuilder state, the feature spec and the SavedModel. It takes *clean trips* and returns minutes. Batch scoring, champion/challenger comparison and the agents use this one.

The pyfunc is logged with MLflow's **models-from-code** pattern (`pyfunc_entry.py` calls `mlflow.models.set_model(...)`) rather than pickling a Python object. Pickling captured TensorFlow resource handles and failed; logging code is also easier to review.

### 9.2 Aliases, not stages

```python
# src/taxieta/registry.py
def promote(version: str) -> None:
    current = get_alias_version("champion")
    if current:
        client.set_registered_model_alias(name, "previous", current)   # one-step rollback
    client.set_registered_model_alias(name, "champion", version)
```

* `challenger` = latest candidate that beat the baseline.
* `champion` = what production serves. The API's init container resolves `models:/taxieta-duration@champion`.
* `previous` = the last champion, so `rollback()` is a single alias move.

`compare_on_frame()` scores champion and challenger on the same fresh data and recommends promotion only if the challenger improves MAE by at least `promotion_min_improvement` (1%).

**Promotion is code.** In production nobody calls `promote()` by hand. The file `deploy/model-release.yaml` names the champion version; a PR that changes it (usually opened by the lifecycle agent) runs `promote-model.yml` after a human approves the `prod` environment.

### 9.3 MLflow for the LLM side too

* **Prompt registry:** `scripts/register_prompts.py` pushes `src/taxieta/agents/prompts/*.md` as versioned prompts with a `production` alias. Agents load `prompts:/taxieta-<name>@production` and fall back to the repo copy if MLflow is unreachable.
* **Tracing:** the agent service calls `mlflow.langchain.autolog()`, so every graph run (prompts, tool calls, outputs, latency) is visible in the MLflow UI next to the model runs.
* **Agent evals** are logged as MLflow runs in the `taxieta-agent-evals` experiment.

**Local backend.** The default tracking URI is `sqlite:///mlflow.db`. MLflow 3 put the plain-file store into maintenance mode, so the project uses a database backend everywhere (SQLite locally, PostgreSQL on Azure).

---

## 10. ML orchestration: Kubeflow Pipelines

**Why Kubeflow for training.** Each step runs in its own container with its own resources, the UI shows lineage and metrics per run, and runs are submitted with parameters by Airflow or by an agent. It runs standalone (Kubeflow Pipelines only, not the full Kubeflow platform) to keep the cluster light.

```python
# pipelines/kubeflow/pipeline.py
@dsl.pipeline(name="taxieta-training")
def taxieta_training(epochs: int = 0, min_months: int = 6, trigger: str = "manual"):
    v = validate_data(min_months=min_months)
    t = train(epochs=epochs, trigger=trigger).after(v)
    t.set_cpu_request("4").set_memory_request("16Gi")
    r = register_if_better(train_summary=t.outputs["Output"])
    for step in (v, t, r):
        step.set_env_variable("TAXIETA_MLFLOW_TRACKING_URI", MLFLOW_URI)
        kubernetes.mount_pvc(step, pvc_name="taxieta-lake", mount_path="/data")
        kubernetes.add_pod_label(step, "azure.workload.identity/use", "true")
```

* Every component uses the **same training image** that CI built and scanned, so pipeline code is the tested code.
* `train` logs Kubeflow metrics (`dsl.Metrics`) *and* MLflow metrics: Kubeflow for the pipeline view, MLflow as the system of record.
* `register_if_better` only registers a **challenger**. Promotion is deliberately a separate, human-gated step.
* `trigger` records who started the run (`manual`, `airflow-fallback-2025-01`, `lifecycle-agent-2025-01`) as an MLflow tag.
* CI compiles the pipeline (`make pipeline-compile`) so a broken pipeline definition fails the PR.

---

## 11. Serving: FastAPI, TF Serving, Docker, Kubernetes, Helm

### 11.1 Request path

```mermaid
sequenceDiagram
    participant C as Client
    participant G as FastAPI gateway
    participant F as FeatureBuilder
    participant T as TF Serving (sidecar)
    C->>G: POST /predict {trips: [...]}
    G->>G: Pydantic validation (422 on bad input)
    G->>F: transform(trips)   (same code as training)
    G->>T: POST localhost:8501 /v1/models/taxieta:predict
    T-->>G: duration_min
    G->>G: clip to [1, 240], Prometheus metrics
    G-->>C: {model_version, predictions}
    G->>G: background task: append to prediction log
```

### 11.2 FastAPI gateway (`src/taxieta/serving/app.py`)

* **Contracts:** `Trip` validates zone ids (1 to 263), distance (0 to 100 miles), passengers (1 to 6), and parses timestamps; batches are limited to 1,000 trips.
* **Backends behind one interface:** `TFServingBackend` (production) and `LocalBackend` (development and tests) both accept TF Serving's columnar `inputs` format, so tests exercise the real code path without a TF Serving container.
* **Observability:** Prometheus counters and histograms for requests, end-to-end latency, model latency, predicted-minutes distribution and trips scored.
* **Prediction log:** every prediction is appended as JSONL, partitioned by date, in a background task so it adds no latency. These logs feed drift monitoring and, joined with actual durations later, performance monitoring.
* **Guardrail:** predictions are clipped to 1 to 240 minutes; a model bug can never return a negative ETA.
* **Health:** `/health` (liveness), `/ready` (model loaded), `/model-info` (version and run id).

### 11.3 Why a TF Serving sidecar

TF Serving is purpose-built for TensorFlow inference, hot-loads versioned SavedModels and exposes its own metrics. Running it as a **sidecar in the same pod** keeps the gateway-to-model hop on localhost (no extra network hop or Service), and the gateway image stays small because it does not need TensorFlow.

### 11.4 Docker (`docker/`)

| Image | Contents | Notes |
| --- | --- | --- |
| `api` | taxieta + `[serve]` extras | No TensorFlow; multi-stage wheel build; non-root UID 10001; HEALTHCHECK |
| `train` | taxieta + `[train,monitor]` | Used by Kubeflow components, Airflow pods and the model-fetch init container |
| `agents` | taxieta + `[agents,serve]` + docs | Docs are baked in for the copilot's retrieval index |

`docker-compose.yml` runs the same services locally: PostgreSQL, MLflow, TF Serving, the API, Prometheus and Grafana.

### 11.5 Helm chart (`deploy/helm/taxieta-api`)

* **Init container** runs `taxieta.serving.fetch_model --alias champion`, pulling the SavedModel into TF Serving's directory layout and the FeatureBuilder state into a shared `emptyDir`.
* **Two containers:** gateway and TF Serving, each with probes and resource limits.
* **HPA** on CPU (2 to 10 replicas), **PodDisruptionBudget** (`minAvailable: 1`), `maxUnavailable: 0` rolling updates.
* **Canary:** the same chart installed as `taxieta-api-canary` with `ingress.canary.enabled=true` adds NGINX canary annotations with a traffic weight, serving the `challenger` alias.
* **Workload Identity** via the service-account annotation.

---

## 12. Monitoring: Prometheus, Grafana, Evidently, PSI

Two kinds of monitoring:

**Operational** (seconds to minutes): Prometheus scrapes the gateway and TF Serving; Grafana shows latency, error rate and throughput; Alertmanager sends alerts to the **incident-responder agent** (`/alerts`) before paging a person.

**Model** (monthly): `src/taxieta/monitoring/drift.py` compares the new month with the reference month.

* **Evidently** runs per-column statistical tests (K-S, chi-square or Z-test for small samples; Wasserstein or Jensen-Shannon distance for large ones) and writes an HTML report. The code reads each test's method to interpret its value correctly: p-value methods drift *below* the threshold, distance methods drift *at or above* it.
* **PSI** (Population Stability Index), implemented in NumPy, gives one explainable number per feature that the agent reasons about:

```python
def psi(reference, current, bins=10, eps=1e-4):
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, edges)[0] / len(reference) + eps
    cur_pct = np.histogram(current, edges)[0] / len(current) + eps
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
```

* **Schema changes** from `schema_diff` (a new upstream column always triggers re-validation).
* **Performance check:** the champion's MAE on last month vs this month once actual durations are known; a degradation of 10% or more recommends a retrain.

The result, `reports/drift/<month>.json`, is the lifecycle agent's main input.

**Note on library versions:** Evidently 0.7 does not yet support pandas 3, so the project pins `pandas<3`.

---

## 13. CI/CD: GitHub Actions

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `ci.yml` | Every PR and push to main | Ruff lint and format, mypy, unit tests, end-to-end training test, Kubeflow compile, gitleaks secret scan, `terraform validate`, `helm lint`, build all three images, Trivy scan (fails on fixable HIGH/CRITICAL) |
| `cd.yml` | Push to main touching app code | OIDC login to Azure, build and push images to ACR tagged with the git SHA, Helm deploy to staging (serving the challenger), smoke test, then **prod behind a required-reviewer environment**, Helm `--atomic` so a failed rollout reverts itself |
| `promote-model.yml` | Merge that changes `deploy/model-release.yaml` | Canary deploy at the configured weight, 15-minute Prometheus health check (`scripts/canary_check.py`), move the MLflow `champion` alias, restart prod, remove canary |
| `agent-evals.yml` | Agent or eval changes, weekly | Runs the lifecycle-agent evals with the real Hugging Face model; fails below 80% decision accuracy or 100% parse rate |

**Public-repo safety:**

* No secrets in the repository; gitleaks in CI and as a pre-commit hook.
* Azure access is OIDC-only and scoped to `main` and the `staging`/`prod` environments of this repository.
* Deploy jobs never run on `pull_request`, so pull requests from forks only run lint, tests and builds.
* `agent-evals` only runs in the owner's repository (it needs the Hugging Face token).

**The three CD paths share one gate.** Code changes, model promotions and agent-proposed rollbacks all reach production only through a merged commit and the `prod` environment approval.

---

## 14. Agentic AI: LangGraph and Hugging Face

### 14.1 Where agents sit in the lifecycle

| Agent | Triggered by | Can read | Can do | Human gate |
| --- | --- | --- | --- | --- |
| Lifecycle (`lifecycle.py`) | Airflow, after the monthly drift report | Drift report, champion summary | Start a training run; open a promotion PR | PR review + `prod` approval |
| Data quality (`data_quality.py`) | Airflow `process_month` failure | Data-quality report | Classify root cause, propose a cleaning rule, block training | Reviewer applies the rule |
| Incident responder (`incident.py`) | Alertmanager webhook | Prometheus, release file, champion | Open a rollback PR | PR review + `prod` approval |
| Ops copilot (`copilot.py`) | A person (`/chat`) | Docs, runbooks, model cards, registry, drift reports | Nothing (read-only) | Not needed |

### 14.2 LLM provider: open Hugging Face models

`src/taxieta/agents/llm.py` returns a LangChain chat model chosen by environment variable only:

| `TAXIETA_LLM_PROVIDER` | Model | Use |
| --- | --- | --- |
| `huggingface` (default) | `Qwen/Qwen2.5-7B-Instruct` via Hugging Face Inference Providers | Pay per use, no GPU to manage; needs `HF_TOKEN` |
| `vllm` | Same model on vLLM, on the AKS spot GPU pool | Shows self-hosted LLM serving on Kubernetes |
| `ollama` | Same model on a laptop | Local development |
| `fake` | Scripted responses | Tests, CI, offline demos |

Switching to any OpenAI-compatible endpoint later (including Azure OpenAI) is a configuration change.

Embeddings for the copilot use Hugging Face `sentence-transformers/all-MiniLM-L6-v2` when installed, with a TF-IDF fallback so CI does not need PyTorch (`retrieval.py`).

### 14.3 Workflow graphs, not free-form agents

The lifecycle agent is a LangGraph `StateGraph`. Evidence gathering and actions are deterministic nodes; the LLM is used only where judgement is needed.

```mermaid
flowchart LR
    S((start)) --> E[gather_evidence]
    E --> D{decide_retrain<br/>LLM + guardrails}
    D -->|no| N[no_action]
    D -->|yes| T[train]
    T --> C{compare<br/>champion vs challenger}
    C -->|not better| N
    C -->|better| M[write_model_card<br/>LLM]
    M --> P[propose_promotion<br/>PR]
    N --> X((end))
    P --> X
```

Why this shape rather than a ReAct loop:

* **Reliable with open models.** A 7B model reliably answers one well-scoped question with JSON; it is much less reliable at planning a multi-step tool sequence on its own.
* **Testable.** Each node is a function; the graph runs in tests with a scripted LLM and fake training (see `tests/unit/test_agents.py`).
* **Auditable.** The state at the end (evidence, decision, guardrail override, comparison, PR) is a complete record of why something happened.

The ops copilot *is* a tool-calling loop (LangGraph `ToolNode` + `tools_condition`), because open-ended questions need it, but it only has read tools and a capped recursion limit.

### 14.4 Structured output that works with any model

```python
def structured_call(llm, system, user, schema, retries=1):
    """Ask for JSON matching `schema`, validate with Pydantic, feed errors back once."""
    messages = [SystemMessage(f"{system}\n\nRespond with ONE JSON object only, matching:\n{schema_hint}"),
                HumanMessage(user)]
    for attempt in range(retries + 1):
        text = llm.invoke(messages).content
        try:
            return schema.model_validate(extract_json(text))     # tolerant of ```json fences and prose
        except (ValueError, ValidationError) as err:
            messages += [HumanMessage(f"That was not valid. Error: {err}. Return only the corrected JSON object.")]
    raise RuntimeError(...)
```

This does not depend on provider-specific function calling, which varies across open models. Output schemas live in `agents/schemas.py` (`RetrainDecision`, `DataQualityTriage`, `IncidentDiagnosis`).

### 14.5 Guardrails

| Guardrail | Where |
| --- | --- |
| A schema change or a champion MAE degradation of 10% or more **always** retrains, whatever the LLM says (`guardrail_override` is recorded) | `lifecycle._hard_rules` |
| Promotion requires the challenger to beat the champion by the configured margin, regardless of the LLM | `registry.compare_on_frame` + graph edge |
| If the LLM fails to produce valid output twice, the agent falls back to the rule-based recommendation | `decide_retrain` |
| Missing columns always block training, even if the LLM says otherwise | `data_quality.triage` |
| Rollback only if the diagnosis says the *model* is the cause | `incident.act` |
| Tools are allow-listed typed functions; no shell, no kubectl | `agents/tools.py` |
| The only outward write is a pull request; `TAXIETA_AGENT_DRY_RUN=true` by default writes a PR preview file instead | `tools.open_promotion_pr` |
| Recursion limit on the copilot loop | `copilot.build_copilot_graph` |

### 14.6 Evaluating the agents

`tests/agent_evals/lifecycle_cases.json` holds labelled scenarios (stable month, congestion-pricing schema change, major PSI shift, minor seasonal shift, MAE degradation without PSI, missing columns). `python -m taxieta.agents.evals` runs them against the real model and reports:

* **decision accuracy** (retrain yes/no against the label),
* **parse rate** (valid JSON without the fallback),
* **grounding rate** (every feature named in the rationale exists in the evidence).

Results are logged to MLflow; `agent-evals.yml` fails if accuracy drops below 80%. A prompt change is therefore tested like a code change.

---

## 15. End-to-end walkthrough

Everything below runs on a laptop with synthetic data. Outputs are real, captured from this repository (exact numbers vary slightly by CPU).

### Step 1: process a month

```bash
python -m taxieta.data.pipeline --month 2025-01 --synthetic
```

```json
{
  "month": "2025-01",
  "status": "ok",
  "schema": {"missing": [], "new": [], "optional_present": ["cbd_congestion_fee"]},
  "cleaning": {"rows_in": 60000, "rows_out": 58306, "drop_rate": 0.0282,
               "dropped": {"pickup_outside_month": 300, "duration_out_of_range": 507,
                           "distance_out_of_range": 297, "negative_fare": 295, "...": "..."}}
}
```

### Step 2: train and register

```bash
make train-synthetic
```

```json
{
  "run_id": "a143b116...",
  "model_uri": "models:/m-6a4c...",
  "baseline": {
    "mae": 7.339,
    "rmse": 14.506,
    "median_ae": 3.229,
    "p90_ae": 17.797,
    "mape": 0.222,
    "bias": -3.286
  },
  "tensorflow": {
    "mae": 5.902,
    "rmse": 10.033,
    "median_ae": 3.209,
    "p90_ae": 14.183,
    "mape": 0.214,
    "bias": -0.24
  },
  "beats_baseline": true,
  "model_version": "1"
}
```

The TensorFlow model beats the LightGBM baseline on the holdout month (MAE 5.90 vs 7.34 minutes, RMSE 10.0 vs 14.5) and is registered as version 1. Being the first model, it is also the `champion`. On this synthetic data the gradient-boosted baseline under-predicts long trips (bias −3.3 minutes); on real TLC data expect a much closer race, which is exactly why the baseline gate exists.

### Step 3: serve

```bash
make fetch-model && make serve
curl -s localhost:8080/predict -H 'content-type: application/json' \
  -d '{"trips":[{"pickup_datetime":"2024-01-15T08:30:00","pu_location_id":132,"do_location_id":161,"trip_distance":17.2,"passenger_count":1}]}'
```

```json
{"model_version": "1", "predictions": [{"duration_min": 126.36}, {"duration_min": 7.05}]}
```

(The second trip in the captured run was a 0.9-mile late-evening trip. Synthetic zones are placed at random inside a NYC-sized box, so absolute minutes for a given zone pair are not meant to match real Manhattan geography.)

### Step 4: a drift month arrives

```bash
make drift-demo     # reference 2024-12, current 2025-01 (congestion pricing)
```

```json
{
  "reference_label": "2024-12",
  "current_label": "2025-01",
  "n_reference": 58079,
  "n_current": 58293,
  "psi": {
    "dow_cos": 0.0397,
    "dow_sin": 0.0297,
    "duration_min": 0.0229,
    "pu_borough": 0.0104
  },
  "evidently_drifted_share": 0.0,
  "evidently_drifted_columns": [],
  "schema_changes": {
    "missing": [],
    "new": [],
    "optional_present": [
      "cbd_congestion_fee"
    ]
  },
  "retrain_recommended": true,
  "reasons": [
    "new optional columns appeared: ['cbd_congestion_fee']"
  ],
  "performance": {
    "reference_mae": 5.877,
    "current_mae": 6.4636,
    "relative_change": 0.0998
  }
}
```

Feature PSI barely moves (all below 0.1), but the champion's MAE rose 9.98%, just under the 10% trigger, and the schema change alone recommends a retrain. A good example of why the report combines several signals.

### Step 5: the lifecycle agent decides

```bash
TAXIETA_LLM_PROVIDER=huggingface HF_TOKEN=... make agent-demo
```

The graph reads the drift report and champion summary, the LLM returns a `RetrainDecision`, the schema-change guardrail guarantees a retrain, the agent trains a challenger, compares it with the champion on the newest data, and, if it is better, writes a model card and a promotion PR (a preview file in `reports/agent_prs/` while `TAXIETA_AGENT_DRY_RUN=true`). A run with a deliberately contrarian scripted LLM, from the integration check of this repository:

```json
{
  "outcome": "retrained_not_promoted",
  "decision": {
    "retrain": true,
    "risk_level": "low",
    "suspected_causes": [],
    "rationale": "All PSI values are below 0.1, so feature distributions are stable."
  },
  "guardrail_override": "guardrail forced retrain: upstream schema change",
  "comparison": {
    "champion": {
      "version": "1",
      "mae": 6.479,
      "rmse": 10.949,
      "p90_ae": 15.58
    },
    "challenger": {
      "version": "3",
      "mae": 6.458,
      "rmse": 10.692,
      "p90_ae": 15.09
    },
    "relative_mae_improvement": 0.0032,
    "recommend_promotion": false
  },
  "pr": null
}
```

The scripted LLM said "do not retrain"; the guardrail overrode it because of the schema change. The challenger, retrained on the seven months ending January 2025, improved MAE by only 0.3% on fresh January data. That is below the 1% promotion margin, so no PR was opened: the comparison, not the LLM, decides promotion. The promotion path itself (PR opened, model card attached) is covered by `test_drift_leads_to_promotion_pr`.

### Step 6: approve and promote (on Azure)

Merging the agent's PR changes `deploy/model-release.yaml`. `promote-model.yml` waits for a `prod` approval, deploys a 10% canary serving the challenger, watches error rate and p95 latency for 15 minutes, moves the `champion` alias and restarts the API. If anything regresses later, the incident agent can open a rollback PR that moves the alias back to `previous`.

---

## 16. Deploying to Azure

Prerequisites: Azure subscription with Owner on a resource group, Azure CLI, Terraform 1.6+, Helm 3, kubectl, a Hugging Face token.

```bash
# 1. State storage (once) and infrastructure
cp infra/terraform/backend.hcl.example infra/terraform/backend.hcl          # fill in
cp infra/terraform/terraform.tfvars.example infra/terraform/terraform.tfvars
make tf-plan && terraform -chdir=infra/terraform apply

# 2. Cluster access and platform services
az aks get-credentials -g $(terraform -chdir=infra/terraform output -raw resource_group) \
                       -n $(terraform -chdir=infra/terraform output -raw aks_name)
make platform        # ingress-nginx, MLflow, Airflow, Kubeflow Pipelines, kube-prometheus-stack, lake PVCs

# 3. GitHub: Settings > Environments: create `staging` and `prod` (prod with required reviewers), `evals`
#    Variables: AZURE_CLIENT_ID (terraform output github_client_id), AZURE_TENANT_ID, AZURE_SUBSCRIPTION_ID,
#               ACR_NAME, AKS_NAME, AKS_RESOURCE_GROUP, BASE_DOMAIN, MLFLOW_TRACKING_URI, PROMETHEUS_URL
#    Secret (evals environment only): HF_TOKEN

# 4. Push to main: CD builds images, deploys staging, waits for your approval, deploys prod.
# 5. Unpause the `taxieta_monthly` DAG in Airflow: it backfills 2025 month by month.
```

Tear down with `terraform destroy`; between demos, `az aks stop` stops compute charges for the cluster nodes.

---

## 17. Testing strategy

| Layer | What is tested | File |
| --- | --- | --- |
| Data | Contracts accept clean synthetic data; each cleaning rule catches its defect; counts add up; imputation; downcast memory; schema diff | `tests/unit/test_clean.py` |
| Features | Haversine against a known distance; cyclical wrap-around at midnight; target-encoding shrinkage; unseen pairs; **single-row equals batch-row** (skew guard); save/load round trip | `tests/unit/test_features.py` |
| Model | Output shape and positivity; untrained net predicts the geometric mean; unseen zone goes to OOV; loss decreases; **SavedModel signature equals Keras output**; LR schedule | `tests/unit/test_model.py` |
| API | Happy path; four kinds of invalid input return 422; batch limit; metrics; model info; prediction logging | `tests/unit/test_api.py` |
| Monitoring | PSI on identical, shifted and constant data; categorical PSI; drift decision | `tests/unit/test_drift.py` |
| Agents | JSON extraction; retry and give-up; stable month does nothing; drift leads to a PR; guardrail override; worse challenger not promoted; LLM failure fallback; missing report; data-quality guardrail; retrieval | `tests/unit/test_agents.py` |
| End to end | Train, register, load by alias, predict, second run, compare, promote, rollback | `tests/integration/test_training_e2e.py` |
| Agent quality | Labelled decision cases with the real LLM | `tests/agent_evals/`, `agent-evals.yml` |
| Infra | `terraform validate`, `helm lint`, Kubeflow compile, image scans | `ci.yml` |

`make test` runs the 49 fast tests in about 40 seconds; `make test-all` adds the end-to-end test (about 75 seconds more on 4 CPU cores).

---

## 18. Design decisions and trade-offs

| Decision | Why | Cost |
| --- | --- | --- |
| Self-hosted MLflow on AKS instead of Azure ML | Shows the tool itself; portable | You operate it (Postgres, upgrades) |
| Airflow *and* Kubeflow | Each is best at its job; mirrors real platform teams | Two systems to run |
| TF Serving sidecar + FastAPI gateway | Shared feature code in Python, optimised inference in C++, small gateway image | Two containers per pod |
| Feature engineering outside the TF graph (pandas), preprocessing layers inside | pandas is a required skill and easier to test; vocab/normalisation inside the graph remove the riskiest skew | The gateway must run the FeatureBuilder |
| Agents propose, humans approve | Safe by construction; agents are useful without being trusted | A person is on the promotion path |
| Workflow graphs over autonomous agents | Reliable with 7B open models, testable, auditable | Less "magic" |
| Open Hugging Face models | No vendor lock-in, no Azure OpenAI access needed | Weaker reasoning than frontier models; mitigated by structured prompts, guardrails and evals |
| Synthetic data for tests and CI | Fast, deterministic, no downloads | Benchmark numbers are indicative; rerun on real data |
| `pandas<3` | Evidently 0.7 is not compatible with pandas 3 yet | Revisit when Evidently updates |

---

## 19. Verification status

What was executed while building this repository, and what still needs a live environment:

| Component | Verified here | How |
| --- | --- | --- |
| Data, features, model, training, registry, API, drift, agents | Yes | 50 automated tests pass (Python 3.12, TensorFlow 2.22, MLflow 3.18, LangGraph 1.3) |
| End-to-end train, register, serve, predict | Yes | Integration test and manual runs above |
| Lint, formatting, type checks | Yes | `ruff`, `mypy` clean |
| Kubeflow pipeline | Compiles | `taxieta_training.yaml` committed |
| Terraform | Validates | `terraform validate` with azurerm 4.81 |
| Airflow DAG | Syntax only | Not run against an Airflow scheduler yet |
| Helm chart, Docker images, GitHub Actions | Written, not yet run | Run on the first push (CI lints the chart and builds the images) |
| Real TLC data, Azure deployment, Hugging Face model | Not yet | Need network access to TLC, an Azure subscription, and an `HF_TOKEN` |

Version pins to keep in step: TF Serving's image (`tensorflow/serving:2.18.0` in the chart and compose file) must be able to load SavedModels from the TensorFlow version used for training; if TF Serving rejects an op, move the image to the release matching your training TensorFlow.
