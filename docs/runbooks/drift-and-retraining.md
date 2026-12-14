# Runbook: drift and retraining

## When this applies
The monthly `taxieta_monthly` DAG produced `reports/drift/<month>.json` with `retrain_recommended: true`,
or the lifecycle agent opened a promotion PR.

## How to read a drift report
- **PSI per feature**: below 0.1 stable, 0.1 to 0.25 minor shift, above 0.25 major shift.
- **evidently_drifted_columns**: columns whose statistical test flagged drift.
- **schema_changes**: `missing` columns block training; `optional_present` lists known optional columns
  such as `cbd_congestion_fee` (congestion pricing, January 2025).
- **performance.relative_change**: champion MAE this month vs last month. 10% or more triggers a retrain.

## What happens automatically
1. Airflow posts the report to the lifecycle agent.
2. The agent decides; guardrails force a retrain on schema changes or a 10% MAE degradation.
3. A Kubeflow run trains a challenger; it is registered only if it beats the LightGBM baseline.
4. If the challenger beats the champion by at least 1% MAE on the newest data, the agent opens a PR that
   edits `deploy/model-release.yaml` and adds a model card.

## What you do
1. Read the model card in the PR and the MLflow run it links to (holdout MAE by borough especially).
2. Approve the PR. Merging triggers `promote-model.yml`, which waits for the `prod` environment approval.
3. Watch the canary panel in Grafana for 15 minutes; the workflow aborts on its own if the canary is unhealthy.

## If the agent service is down
Airflow's `retrain_if_drifted` task submits the training pipeline from the rule alone. Promotion then
needs a manual PR to `deploy/model-release.yaml`.
