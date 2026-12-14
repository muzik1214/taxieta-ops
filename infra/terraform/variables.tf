variable "subscription_id" { type = string }
variable "prefix" {
  type    = string
  default = "taxieta"
}
variable "location" {
  type    = string
  default = "eastus2"
}
variable "github_repository" {
  description = "owner/repo allowed to deploy via OIDC"
  type        = string
  default     = "muzik1214/taxieta-ops"
}
variable "aks_node_size" {
  type    = string
  default = "Standard_D4s_v5"
}
variable "aks_user_node_count" {
  type    = number
  default = 2
}
variable "enable_gpu_pool" {
  description = "Spot GPU pool for GPU training / self-hosted vLLM. Scales to zero."
  type        = bool
  default     = false
}
variable "tags" {
  type    = map(string)
  default = { project = "taxieta-ops", managed_by = "terraform" }
}
