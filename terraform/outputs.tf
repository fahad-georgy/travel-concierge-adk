output "agent_service_account_email" {
  description = "Least-privilege runtime Service Account email attached to Cloud Run."
  value       = google_service_account.wanderwise_agent.email
}

output "external_api_secret_name" {
  description = "Fully qualified Secret Manager resource ID for external API configuration."
  value       = google_secret_manager_secret.external_api_config.name
}

output "artifact_registry_repository_url" {
  description = "Artifact Registry Docker repository URI for pushing WanderWise images."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.agent_images.repository_id}"
}

output "cloud_run_service_uri" {
  description = "HTTPS endpoint URI of the deployed WanderWise Cloud Run v2 service."
  value       = google_cloud_run_v2_service.wanderwise_service.uri
}
