output "resource_group" { value = azurerm_resource_group.rg.name }
output "aks_name" { value = azurerm_kubernetes_cluster.aks.name }
output "acr_login_server" { value = azurerm_container_registry.acr.login_server }
output "storage_account" { value = azurerm_storage_account.lake.name }
output "key_vault_name" { value = azurerm_key_vault.kv.name }
output "postgres_fqdn" { value = azurerm_postgresql_flexible_server.pg.fqdn }
output "github_client_id" {
  description = "Set as AZURE_CLIENT_ID in GitHub environment variables"
  value       = azurerm_user_assigned_identity.github.client_id
}
output "workload_client_ids" {
  value = { for k, v in azurerm_user_assigned_identity.wl : k => v.client_id }
}
