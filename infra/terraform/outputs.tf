output "vm_name" {
  description = "Name of the engine VM."
  value       = google_compute_instance.engine.name
}

output "service_account" {
  description = "Service account the engine runs as."
  value       = google_service_account.engine.email
}

output "image_repository" {
  description = "Push the engine image here (CI: docker push <this>/engine:<tag>)."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.engine.repository_id}"
}

output "secrets_to_populate" {
  description = "Secret Manager secrets that need a value before the VM can start the engine."
  value       = [for s in google_secret_manager_secret.engine : s.secret_id]
}

output "dashboard_tunnel_command" {
  description = "Open the (private) dashboard on http://localhost:8765 through IAP."
  value       = "gcloud compute ssh ${google_compute_instance.engine.name} --zone ${var.zone} --project ${var.project_id} --tunnel-through-iap -- -L 8765:localhost:8765"
}
