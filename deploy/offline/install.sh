#!/usr/bin/env bash
# Installs a packed bundle without network. Needs docker, kind, kubectl and Helm 4 (the flag
# --rollback-on-failure does not exist in Helm 3).
# Usage: install.sh <kind cluster name>
set -euo pipefail

cluster=${1:?usage: install.sh <kind cluster name>}
cd "$(dirname "$0")"

# A damaged or changed file stops the installation before anything is loaded.
sha256sum --check SHA256SUMS
kind load image-archive images.tar --name "$cluster"
helm upgrade --install mlops mlops-*.tgz --kube-context "kind-$cluster" \
  --namespace mlops --create-namespace --rollback-on-failure --wait --timeout 5m
