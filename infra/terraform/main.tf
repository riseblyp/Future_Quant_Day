# Future Quant Day on Google Cloud.
#
#   one private VM (no public IP) running the engine container
#   + Cloud NAT for outbound market-data / LLM / Telegram calls
#   + Secret Manager for every credential (nothing secret is in this code or in state)
#   + a dedicated least-privilege service account
#   + Artifact Registry for the image built by CI
#
# The dashboard has no authentication, so it is never exposed: reach it with
#   gcloud compute ssh <vm> --tunnel-through-iap -- -L 8765:localhost:8765

locals {
  secret_ids = {
    GEMINI_API_KEY   = "${var.name}-gemini-api-key"
    TELEGRAM_TOKEN   = "${var.name}-telegram-token"
    TELEGRAM_CHAT_ID = "${var.name}-telegram-chat-id"
  }

  image = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.engine.repository_id}/engine:${var.image_tag}"

  required_apis = [
    "compute.googleapis.com",
    "secretmanager.googleapis.com",
    "artifactregistry.googleapis.com",
    "logging.googleapis.com",
    "cloudtrace.googleapis.com",
    "iap.googleapis.com",
  ]
}

resource "google_project_service" "apis" {
  for_each = toset(local.required_apis)

  service            = each.value
  disable_on_destroy = false
}

# ── Identity ────────────────────────────────────────────────────────────

resource "google_service_account" "engine" {
  account_id   = "${var.name}-engine"
  display_name = "Future Quant Day engine"
}

resource "google_project_iam_member" "engine_roles" {
  for_each = toset([
    "roles/logging.logWriter",
    "roles/monitoring.metricWriter",
    "roles/cloudtrace.agent",
  ])

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.engine.email}"
}

# ── Secrets ─────────────────────────────────────────────────────────────
# Only the secret *containers* are managed here. Values are added out of band
# so they never pass through Terraform variables or state:
#
#   printf '%s' "$GEMINI_API_KEY" | gcloud secrets versions add fqd-gemini-api-key --data-file=-

resource "google_secret_manager_secret" "engine" {
  for_each = local.secret_ids

  secret_id = each.value
  labels    = var.labels

  replication {
    auto {}
  }

  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret_iam_member" "engine_access" {
  for_each = google_secret_manager_secret.engine

  secret_id = each.value.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.engine.email}"
}

# ── Image registry ──────────────────────────────────────────────────────

resource "google_artifact_registry_repository" "engine" {
  location      = var.region
  repository_id = "${var.name}-engine"
  format        = "DOCKER"
  description   = "Future Quant Day engine images"
  labels        = var.labels

  depends_on = [google_project_service.apis]
}

resource "google_artifact_registry_repository_iam_member" "engine_pull" {
  location   = google_artifact_registry_repository.engine.location
  repository = google_artifact_registry_repository.engine.name
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${google_service_account.engine.email}"
}

# ── Network: private subnet, egress through NAT, SSH only through IAP ───

resource "google_compute_network" "engine" {
  name                    = "${var.name}-net"
  auto_create_subnetworks = false

  depends_on = [google_project_service.apis]
}

resource "google_compute_subnetwork" "engine" {
  name                     = "${var.name}-subnet"
  region                   = var.region
  network                  = google_compute_network.engine.id
  ip_cidr_range            = var.subnet_cidr
  private_ip_google_access = true
}

resource "google_compute_router" "engine" {
  name    = "${var.name}-router"
  region  = var.region
  network = google_compute_network.engine.id
}

resource "google_compute_router_nat" "engine" {
  name                               = "${var.name}-nat"
  region                             = var.region
  router                             = google_compute_router.engine.name
  nat_ip_allocate_option             = "AUTO_ONLY"
  source_subnetwork_ip_ranges_to_nat = "ALL_SUBNETWORKS_ALL_IP_RANGES"

  log_config {
    enable = true
    filter = "ERRORS_ONLY"
  }
}

resource "google_compute_firewall" "iap_ssh" {
  name        = "${var.name}-allow-iap-ssh"
  network     = google_compute_network.engine.id
  description = "SSH only from Identity-Aware Proxy. No other ingress is allowed."
  direction   = "INGRESS"

  source_ranges = ["35.235.240.0/20"]
  target_tags   = ["${var.name}-engine"]

  allow {
    protocol = "tcp"
    ports    = ["22"]
  }
}

# ── The VM ──────────────────────────────────────────────────────────────

resource "google_compute_instance" "engine" {
  name         = "${var.name}-vm"
  machine_type = var.machine_type
  zone         = var.zone
  tags         = ["${var.name}-engine"]
  labels       = var.labels

  boot_disk {
    initialize_params {
      image = "debian-cloud/debian-12"
      size  = var.boot_disk_gb
      type  = "pd-balanced"
    }
  }

  network_interface {
    subnetwork = google_compute_subnetwork.engine.id
    # No access_config block: the VM has no public IP.
  }

  service_account {
    email  = google_service_account.engine.email
    scopes = ["cloud-platform"]
  }

  shielded_instance_config {
    enable_secure_boot          = true
    enable_vtpm                 = true
    enable_integrity_monitoring = true
  }

  metadata = {
    enable-oslogin         = "TRUE"
    block-project-ssh-keys = "TRUE"
  }

  metadata_startup_script = templatefile("${path.module}/templates/startup.sh.tftpl", {
    image                  = local.image
    registry_host          = "${var.region}-docker.pkg.dev"
    secret_ids             = local.secret_ids
    hitl_approval_required = var.hitl_approval_required
    otlp_endpoint          = var.otlp_endpoint
  })

  allow_stopping_for_update = true

  depends_on = [
    google_compute_router_nat.engine,
    google_secret_manager_secret_iam_member.engine_access,
    google_artifact_registry_repository_iam_member.engine_pull,
    google_project_iam_member.engine_roles,
  ]
}
