# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), the versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-29

### Added

- Kubernetes deployment in `deploy/`, taken from PredictiveMaintenanceMLOps: Helm chart with
  Prometheus and alerts, Terraform and an offline bundle. CI installs the bundle into a
  kind cluster, tests the alert rules, then switches on the API key and checks again.

## [0.1.0] - 2026-12-24

### Added

- Template for binary classifiers on tabular data, taken from PredictiveMaintenanceMLOps: tracked
  training, model registry, serving bundle, API, drift check, comparison with outcomes and report.
- One replaceable module, `domain.py`, with a generated churn dataset as the example.
- The `mlops` command line, a Docker serving image, an optional API key, Prometheus metrics, and a CI
  workflow with a dependency audit.
