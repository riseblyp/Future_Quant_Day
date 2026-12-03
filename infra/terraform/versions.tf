terraform {
  required_version = ">= 1.6.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }

  # Remote state is recommended for anything beyond a personal sandbox:
  #
  # backend "gcs" {
  #   bucket = "<your-tfstate-bucket>"
  #   prefix = "future-quant-day"
  # }
}

provider "google" {
  project = var.project_id
  region  = var.region
  zone    = var.zone
}
