provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  required_apis = toset([
    "aiplatform.googleapis.com",
    "secretmanager.googleapis.com",
    "run.googleapis.com",
    "cloudtrace.googleapis.com",
    "logging.googleapis.com",
    "artifactregistry.googleapis.com",
  ])

  agent_project_roles = toset([
    "roles/aiplatform.user",
    "roles/logging.logWriter",
    "roles/cloudtrace.agent",
  ])
}

resource "google_project_service" "required_apis" {
  for_each = local.required_apis

  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

resource "google_service_account" "wanderwise_agent" {
  project      = var.project_id
  account_id   = "wanderwise-agent-sa"
  display_name = "WanderWise ADK Travel Concierge Runtime SA"
  description  = "Least-privilege runtime identity for the synthetic WanderWise ADK service."

  depends_on = [google_project_service.required_apis]
}

resource "google_project_iam_member" "agent_runtime_roles" {
  for_each = local.agent_project_roles

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.wanderwise_agent.email}"
}

# Secret container only: populate secret versions out-of-band via `gcloud secrets versions add`
# so sensitive secret payloads are never stored in Terraform source or state.
resource "google_secret_manager_secret" "external_api_config" {
  project   = var.project_id
  secret_id = var.external_api_secret_id

  labels = {
    app         = "wanderwise"
    environment = var.environment
    managed_by  = "terraform"
  }

  replication {
    auto {}
  }

  depends_on = [google_project_service.required_apis]
}

resource "google_secret_manager_secret_iam_member" "agent_secret_accessor" {
  project   = google_secret_manager_secret.external_api_config.project
  secret_id = google_secret_manager_secret.external_api_config.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.wanderwise_agent.email}"
}

resource "google_artifact_registry_repository" "agent_images" {
  project       = var.project_id
  location      = var.region
  repository_id = var.artifact_repo_id
  description   = "Docker repository for WanderWise Google ADK container images."
  format        = "DOCKER"

  depends_on = [google_project_service.required_apis]
}

resource "google_cloud_run_v2_service" "wanderwise_service" {
  project  = var.project_id
  name     = var.service_name
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    service_account = google_service_account.wanderwise_agent.email

    scaling {
      min_instance_count = 0
      max_instance_count = 5
    }

    containers {
      image = var.container_image

      ports {
        container_port = 8080
      }

      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = "True"
      }

      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }

      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }

      env {
        name  = "WANDERWISE_USE_SECRET_MANAGER"
        value = "true"
      }

      env {
        name = "WANDERWISE_EXTERNAL_API_CONFIG"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.external_api_config.secret_id
            version = "latest"
          }
        }
      }
    }
  }

  depends_on = [
    google_project_service.required_apis,
    google_secret_manager_secret_iam_member.agent_secret_accessor,
  ]
}
