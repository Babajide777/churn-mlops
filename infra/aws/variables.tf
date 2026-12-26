variable "region" {
  description = "AWS region to deploy to."
  type        = string
  default     = "eu-west-2"
}

variable "image" {
  description = "Image to run. Use a digest from the Deploy workflow, so you know exactly what's running."
  type        = string

  validation {
    condition     = strcontains(var.image, "@sha256:")
    error_message = "Give the image by digest: ghcr.io/babajide777/churn-api@sha256:..."
  }
}

variable "api_key_parameter" {
  description = "Name of the SSM parameter holding the API key. Create it first, so the key never enters Terraform state."
  type        = string
  default     = "/churn-api/api-key"
}

variable "alert_email" {
  description = "Where to send budget alerts."
  type        = string
}

variable "monthly_budget_usd" {
  description = "Send alerts as spending approaches this amount."
  type        = number
  default     = 10
}
