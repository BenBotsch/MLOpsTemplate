#!/usr/bin/env bash
# Checks the chart installed in the current kubectl context and namespace: a prediction, the API
# key if one is given, and that Prometheus scrapes both API pods.
# Usage: smoke.sh <request.json> [API key]
set -euo pipefail

request=${1:?usage: smoke.sh <request.json> [API key]}
key=${2:-}

kubectl port-forward svc/mlops-api 18000:8000 >/dev/null &
kubectl port-forward svc/mlops-prometheus 19090:9090 >/dev/null &
trap 'kill $(jobs -p)' EXIT

# Prints the status code. curl leaves out a header without a value.
predict() {
  curl -s -o /dev/null -w '%{http_code}' --retry 15 --retry-delay 1 --retry-connrefused \
    http://127.0.0.1:18000/predict -H 'Content-Type: application/json' -H "X-API-Key: $1" \
    -d @"$request"
}

expect() {
  echo "$1: status $2, expected $3"
  test "$2" = "$3"
}

expect "predict" "$(predict "$key")" 200
if [ -n "$key" ]; then
  expect "predict without the key" "$(predict "")" 401
  expect "predict with a wrong key" "$(predict "wrong")" 401
fi

# Prometheus reaches a pod only if it sends the key, because /metrics needs it as well. The check
# goes by pod address: right after an upgrade the pods before it can still be listed as up.
for _ in $(seq 45); do
  ips=$(kubectl get pods -l app.kubernetes.io/component=api \
    -o jsonpath='{range .items[*]}{.status.podIP}{"\n"}{end}')
  up=$(curl -s http://127.0.0.1:19090/api/v1/query --data-urlencode 'query=up == 1' || true)
  scraped=0
  for ip in $ips; do
    if grep -qF "\"instance\":\"$ip:8000\"" <<<"$up"; then scraped=$((scraped + 1)); fi
  done
  if [ "$(wc -w <<<"$ips")" -eq 2 ] && [ "$scraped" -eq 2 ]; then
    echo "Prometheus scrapes both pods"
    exit 0
  fi
  sleep 2
done
echo "Prometheus does not scrape both pods: $up"
kubectl get pods -o wide
exit 1
