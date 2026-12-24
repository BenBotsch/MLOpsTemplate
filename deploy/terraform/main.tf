# Installs the chart into an existing cluster: a namespace and one Helm release.
terraform {
  required_version = ">= 1.9"
  required_providers {
    helm = {
      source  = "hashicorp/helm"
      version = "~> 3.0"
    }
    kubernetes = {
      source  = "hashicorp/kubernetes"
      version = "~> 2.35"
    }
  }
}

variable "kube_context" {
  description = "Context of the kubeconfig to install into. No default, so none is hit by accident."
  type        = string
}

variable "namespace" {
  type    = string
  default = "mlops"
}

variable "image_tag" {
  description = "Tag of the mlops image; empty takes the appVersion of the chart."
  type        = string
  default     = ""
}

variable "api_key_secret" {
  description = "Existing Secret with the key api-key in the namespace; empty leaves the API open. See README."
  type        = string
  default     = ""
}

provider "kubernetes" {
  # The kubeconfig comes from KUBE_CONFIG_PATH, otherwise from ~/.kube/config.
  config_context = var.kube_context
}

provider "helm" {
  kubernetes = {
    config_context = var.kube_context
  }
}

resource "kubernetes_namespace_v1" "mlops" {
  metadata {
    name = var.namespace
  }
}

resource "helm_release" "mlops" {
  name      = "mlops"
  namespace = kubernetes_namespace_v1.mlops.metadata[0].name
  chart     = "${path.module}/../helm/mlops"
  atomic    = true
  timeout   = 300

  values = [yamlencode({
    image        = { tag = var.image_tag }
    apiKeySecret = var.api_key_secret
  })]
}
