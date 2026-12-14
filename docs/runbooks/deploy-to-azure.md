# Runbook: deploying to Azure

See [Implementation guide, section 16](../IMPLEMENTATION_GUIDE.md#16-deploying-to-azure) for the full
sequence. Short version:

1. `terraform apply` in `infra/terraform` (remote state in `backend.hcl`).
2. `az aks get-credentials ...` then `make platform`.
3. Configure GitHub environments `staging`, `prod` (required reviewers) and `evals`, and the repository variables.
4. Push to `main`; approve the `prod` deployment.
5. Unpause the `taxieta_monthly` DAG.

Stop the cluster between demos with `az aks stop -g <rg> -n <aks>`; destroy everything with `terraform destroy`.
