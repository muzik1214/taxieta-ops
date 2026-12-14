# ADLS Gen2. `lake` holds the medallion folders (bronze/, silver/, reference/, reports/) and is
# mounted into Airflow and Kubeflow pods; `mlflow` holds model artifacts; `predictions` the API logs.
resource "azurerm_storage_account" "lake" {
  name                            = "st${local.flat}"
  resource_group_name             = azurerm_resource_group.rg.name
  location                        = azurerm_resource_group.rg.location
  account_tier                    = "Standard"
  account_replication_type        = "LRS"
  is_hns_enabled                  = true # hierarchical namespace = ADLS Gen2
  min_tls_version                 = "TLS1_2"
  allow_nested_items_to_be_public = false
  shared_access_key_enabled       = false # identity-only access
  tags                            = var.tags
}

resource "azurerm_storage_container" "containers" {
  for_each              = toset(["lake", "mlflow", "predictions"])
  name                  = each.key
  storage_account_id    = azurerm_storage_account.lake.id
  container_access_type = "private"
}

resource "azurerm_container_registry" "acr" {
  name                = "acr${local.flat}"
  resource_group_name = azurerm_resource_group.rg.name
  location            = azurerm_resource_group.rg.location
  sku                 = "Standard"
  admin_enabled       = false
  tags                = var.tags
}
