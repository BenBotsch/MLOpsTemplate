#!/usr/bin/env bash
# Packs everything an installation without network needs: images, chart, installer, checksums.
# Run on a machine with network after `uv run mlops export`. Usage: pack.sh <output directory>
set -euo pipefail

out=${1:?usage: pack.sh <output directory>}
root=$(cd "$(dirname "$0")/../.." && pwd)
chart=$root/deploy/helm/mlops
tag=$(sed -n 's/^appVersion: "\(.*\)"$/\1/p' "$chart/Chart.yaml")
prometheus=$(sed -n 's/^  image: \(prom\/.*\)$/\1/p' "$chart/values.yaml")

mkdir -p "$out"
docker build -t "mlops:$tag" "$root"
docker pull "$prometheus"
docker save -o "$out/images.tar" "mlops:$tag" "$prometheus"
helm package "$chart" --destination "$out"
cp "$root/deploy/offline/install.sh" "$out/"
(cd "$out" && sha256sum images.tar mlops-*.tgz install.sh >SHA256SUMS)
