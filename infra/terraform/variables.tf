variable "project_id" {
  description = "GCP project that hosts the engine."
  type        = string
}

variable "region" {
  description = "Region for the network, NAT and Artifact Registry."
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "Zone for the VM."
  type        = string
  default     = "us-central1-a"
}

variable "name" {
  description = "Prefix for every resource name."
  type        = string
  default     = "fqd"

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{1,20}$", var.name))
    error_message = "name must be 2-21 chars: lowercase letters, digits and hyphens, starting with a letter."
  }
}

variable "machine_type" {
  description = "VM size. The engine is a single asyncio process; e2-small is enough."
  type        = string
  default     = "e2-small"
}

variable "boot_disk_gb" {
  description = "Boot disk size in GB (image + Chromium + state)."
  type        = number
  default     = 30
}

variable "image_tag" {
  description = "Tag of the engine image in Artifact Registry to run."
  type        = string
  default     = "latest"
}

variable "subnet_cidr" {
  description = "CIDR of the engine subnet."
  type        = string
  default     = "10.20.0.0/24"
}

variable "hitl_approval_required" {
  description = "Require human approval before every entry. Leave true outside back-tests."
  type        = bool
  default     = true
}

variable "otlp_endpoint" {
  description = "OTLP/HTTP endpoint for traces (empty = write spans to logs/traces.jsonl on the VM)."
  type        = string
  default     = ""
}

variable "labels" {
  description = "Labels applied to every resource that supports them."
  type        = map(string)
  default = {
    app        = "future-quant-day"
    managed_by = "terraform"
  }
}
