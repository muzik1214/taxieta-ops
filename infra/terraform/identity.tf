# ---------- Workload Identity: one managed identity per workload ----------
locals {
  workloads = {
    mlflow         = { namespace = "mlops", sa = "mlflow", roles = ["Storage Blob Data Contributor"] }
    airflow-worker = { namespace = "airflow", sa = "airflow-worker", roles = ["Storage Blob Data Contributor"] }
    pipeline       = { namespace = "kubeflow", sa = "pipeline-runner", roles = ["Storage Blob Data Contributor"] }
    taxieta-api    = { namespace = "taxieta", sa = "taxieta-api", roles = ["Storage Blob Data Contributor"] }
    agents         = { namespace = "agents", sa = "taxieta-agents", roles = ["Storage Blob Data Reader"] }
  }
  workload_roles = merge([
    for k, w in local.workloads : { for r in w.roles : "${k}:${r}" => { workload = k, role = r } }
  ]...)
}

resource "azurerm_user_assigned_identity" "wl" {
  for_each            = local.workloads
  name                = "id-${local.name}-${each.key}"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
}

resource "azurerm_federated_identity_credential" "wl" {
  for_each            = local.workloads
  name                = "fic-${each.key}"
  resource_group_name = azurerm_resource_group.rg.name
  parent_id           = azurerm_user_assigned_identity.wl[each.key].id
  audience            = ["api://AzureADTokenExchange"]
  issuer              = azurerm_kubernetes_cluster.aks.oidc_issuer_url
  subject             = "system:serviceaccount:${each.value.namespace}:${each.value.sa}"
}

resource "azurerm_role_assignment" "wl" {
  for_each             = local.workload_roles
  scope                = azurerm_storage_account.lake.id
  role_definition_name = each.value.role
  principal_id         = azurerm_user_assigned_identity.wl[each.value.workload].principal_id
}

# ---------- GitHub Actions: OIDC federation, no client secret ----------
resource "azurerm_user_assigned_identity" "github" {
  name                = "id-${local.name}-github"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
}

resource "azurerm_federated_identity_credential" "github" {
  for_each            = toset(["environment:staging", "environment:prod", "ref:refs/heads/main"])
  name                = "gh-${replace(replace(each.key, ":", "-"), "/", "-")}"
  resource_group_name = azurerm_resource_group.rg.name
  parent_id           = azurerm_user_assigned_identity.github.id
  audience            = ["api://AzureADTokenExchange"]
  issuer              = "https://token.actions.githubusercontent.com"
  subject             = "repo:${var.github_repository}:${each.key}"
}

resource "azurerm_role_assignment" "github_acr_push" {
  scope                = azurerm_container_registry.acr.id
  role_definition_name = "AcrPush"
  principal_id         = azurerm_user_assigned_identity.github.principal_id
}

resource "azurerm_role_assignment" "github_aks_user" {
  scope                = azurerm_kubernetes_cluster.aks.id
  role_definition_name = "Azure Kubernetes Service Cluster User Role"
  principal_id         = azurerm_user_assigned_identity.github.principal_id
}
