variable "project_id" {
  description = "Target Google Cloud project ID hosting WanderWise resources."
  type        = string
}

variable "region" {
  description = "Primary Google Cloud region for Cloud Run and Artifact Registry."
  type        = string
  default     = "us-central1"
}

variable "environment" {
  description = "Deployment environment label (dev, staging, or prod)."
  type        = string
  default     = "prod"
}

variable "service_name" {
  description = "Cloud Run v2 service name for the WanderWise ADK concierge."
  type        = string
  default     = "wanderwise-concierge"
}

variable "artifact_repo_id" {
  description = "Artifact Registry Docker repository ID for WanderWise images."
  type        = string
  default     = "wanderwise-agents"
}

variable "container_image" {
  description = "Container image URI deployed to the Cloud Run v2 service."
  type        = string
  default     = "us-docker.pkg.dev/cloudrun/container/hello:latest"
}

variable "external_api_secret_id" {
  description = "Secret Manager secret ID holding runtime external API configuration."
  type        = string
  default     = "wanderwise-external-api-config"
}
