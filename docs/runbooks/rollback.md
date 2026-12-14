# Runbook: rolling back a model

## Symptoms
Error rate or p95 latency rises, or the predicted-minutes distribution shifts, right after a promotion.

## Fast path (agent)
Alertmanager sends the alert to the incident agent. If it attributes the incident to the model, it opens a
PR that sets `champion_version` in `deploy/model-release.yaml` back to the `previous` alias. Approve and merge.

## Manual path
```bash
python -c "from taxieta.registry import rollback; print(rollback())"   # moves champion back to previous
kubectl -n taxieta rollout restart deploy/taxieta-api
kubectl -n taxieta rollout status deploy/taxieta-api
```
Then open a PR updating `deploy/model-release.yaml` so the repository matches production.

## Infrastructure, not the model?
If pods are restarting or CPU is saturated, rollback will not help. Check `kubectl -n taxieta describe pod`,
the HPA (`kubectl -n taxieta get hpa`) and TF Serving logs (`kubectl logs <pod> -c tf-serving`).
