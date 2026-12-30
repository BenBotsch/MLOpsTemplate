<div align="center">

# MLOps Template

**Describe one prediction problem in one module and get the whole lifecycle around it.**

[![CI](https://github.com/BenBotsch/MLOpsTemplate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BenBotsch/MLOpsTemplate/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/tag/BenBotsch/MLOpsTemplate?label=release&sort=semver)](https://github.com/BenBotsch/MLOpsTemplate/releases)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)
![scikit-learn models](https://img.shields.io/badge/scikit--learn-models-f7931e?logo=scikitlearn&logoColor=white)
![MLflow registry](https://img.shields.io/badge/MLflow-registry-0194e2?logo=mlflow&logoColor=white)
![FastAPI API](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Docker image](https://img.shields.io/badge/Docker-image-2496ed?logo=docker&logoColor=white)
![Prometheus metrics](https://img.shields.io/badge/Prometheus-metrics-e6522c?logo=prometheus&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Example report](results/report.md) · [Adapting the template](docs/adapting.md) · [Changelog](CHANGELOG.md) · [Portfolio](https://portfolio.bennybotsch.workers.dev/en/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/banner-dark.svg">
  <img src="docs/readme/banner.svg" alt="Five steps: describe the problem in one module, train with tracked runs and one champion, export one bundle with its hash, serve it through a strict API with Prometheus metrics, watch input drift and real outcomes.">
</picture>

</div>

A template for binary classifiers on tabular data. Training, model registry, serving container,
drift check and report are ready to use; the prediction problem itself lives in
[`domain.py`](src/mlops_template/domain.py). The included example predicts which customers cancel a
subscription. Its data is generated, so everything runs without a download.

[PredictiveMaintenanceMLOps](https://github.com/BenBotsch/PredictiveMaintenanceMLOps) is the
project this template was taken from, a full case study on a public dataset.
More of my projects are on [my portfolio](https://portfolio.bennybotsch.workers.dev/en/).

## Contents

- [Overview](#overview)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Usage](#usage)
  - [Run the pipeline](#run-the-pipeline) · [Ask the API](#ask-the-api) ·
    [Make it yours](#make-it-yours)
- [Results](#results)
- [Operation](#operation)
  - [Watching a model](#watching-a-model) · [Operating the API](#operating-the-api) ·
    [Kubernetes](#kubernetes)
- [Limits](#limits)
- [Project layout](#project-layout)
- [Development](#development)
- [License](#license)

## Overview

| Part | What you get |
| --- | --- |
| Data | One schema validates the training data, the API requests and later batches |
| Training | Four candidates as MLflow runs, with the hash of the data they saw |
| Promotion | A new model becomes champion only if it is at least as good on the current validation data |
| Bundle | Model, threshold, test metrics and drift reference; no pickle, checked by SHA-256 |
| API | FastAPI with strict validation, optional API key, Prometheus metrics and JSON logs |
| Monitoring | Drift per input and a comparison with labelled outcomes, both with their own exit status |
| Report | Metrics with intervals, tables and figures for light and dark pages |
| Quality | Strict types, tests on invented data, locked dependencies and a full pipeline run in CI |

## How it works

```mermaid
flowchart LR
    A[domain.py] --> B[mlops prepare]
    B --> C[mlops train]
    C --> D[(MLflow registry)]
    D -->|champion| E[mlops export]
    E --> F[bundle/]
    F --> G[mlops serve / Docker]
    F --> H[mlops report]
    F --> I[mlops drift / evaluate]
```

Training and serving share exactly one artefact, the bundle. The serving image contains neither
MLflow nor the training data, so a broken tracking server cannot take the API down.

## Installation

You need Git, [uv](https://docs.astral.sh/uv/) and, for the container, Docker.

```sh
git clone https://github.com/BenBotsch/MLOpsTemplate.git
cd MLOpsTemplate
uv sync
```

For a project of your own, create the repository with **Use this template** on GitHub and clone
that one.

## Usage

### Run the pipeline

```sh
uv run mlops prepare        # writes data/dataset.csv
uv run mlops train          # MLflow tracking and registry in mlflow.db
uv run mlops export         # writes bundle/
uv run mlops report         # writes results/
uv run mlops serve          # http://127.0.0.1:8000/docs
```

### Ask the API

```sh
curl -s http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{"records": [{"contract": "monthly", "tenure_months": 3, "monthly_fee": 60,
       "usage_hours": 2, "support_calls": 4, "late_payments": 1}]}'
```

The answer has a `probability` and a yes/no `positive` for each record, with the model version and
the threshold. The container serves the same bundle:

```sh
docker build -t mlops .
docker run --rm -p 8000:8000 -e MLOPS_API_KEY=change-me mlops
```

### Make it yours

1. Create a repository with **Use this template**.
2. Replace `domain.py`: the record, the target, the engineered features and where the data comes
   from.
3. Replace `tests/test_domain.py` and, for real data, the generator in `tests/conftest.py`.
4. Run the pipeline and fill in the [model card](docs/model_card.md).

[Adapting the template](docs/adapting.md) explains every name in `domain.py`, how to pin a download
and how to rename the package.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/pr-curves-dark.svg">
  <img src="results/figures/pr-curves.svg" alt="Precision-recall curves of the four candidates on the validation data of the example; the one with the highest PR-AUC is registered.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/drift-dark.svg">
  <img src="results/figures/drift.svg" alt="Population stability index per input: every input of the test split is below the warning level, the shifted monthly fee is in the alert zone.">
</picture>

All tables and figures of the example are in [results/report.md](results/report.md). They come from
the exported bundle, so they describe exactly what is served.

## Operation

### Watching a model

`mlops drift <csv>` compares at least 500 records with the training data. `mlops evaluate <csv>`
needs the target column too and compares precision and recall with the test metrics.

| Exit status | Meaning |
| ---: | --- |
| 0 | nothing found |
| 1 | the command failed, for example on an invalid file |
| 2 | wrong usage |
| 3 | an input raises a drift alert, or precision or recall is worse than uncertainty explains |

A scheduled job can react to status 3. The same drift check is available at `/drift`, and `/metrics`
exposes requests, latency, scored records, predicted positives and the last drift values.

### Operating the API

- `MLOPS_API_KEY`: if set, `/predict`, `/drift`, `/metadata` and `/metrics` need the key in the
  `X-API-Key` header. `/health` and `/ready` never do. TLS and rate limiting belong to a reverse
  proxy.
- `MLOPS_LOG_LEVEL`: log level, `INFO` by default. Records and predictions are never logged.
- `/predict` takes up to 1,000 records, `/drift` up to 10,000, and a request body up to 2 MiB.

### Kubernetes

`deploy/` installs the API on Kubernetes. Nothing here changes the serving image.

- `deploy/helm/mlops/` is a Helm chart: two API replicas, probes on `/health` and `/ready`, a
  non-root user with a read-only root file system, and the API key from an existing Secret
  (`--set apiKeySecret=<name>`, key `api-key`).
- With `prometheus.enabled` (the default) the chart also runs a Prometheus of a pinned version. It
  finds every API pod through a headless service, because each pod counts only its own requests.
  Alerts fire when fewer pods are up than the chart asks for, when more than 5 % of requests end in
  a 5xx (probes and scrapes do not count), and when the `mlops_drift_psi` of an input passes the
  alert level of `mlops drift`. The gauge changes only when a pod answers `/drift` again or
  restarts, so this alert can outlast the drift it reports. Prometheus keeps its data in the pod, so
  a restart loses it.
- `deploy/terraform/` creates the namespace and the Helm release in a cluster that already exists.
  `kube_context` has no default, so nothing is installed into the wrong cluster by accident. For an
  API key, create the namespace first (`terraform apply -target=kubernetes_namespace_v1.mlops`),
  then the Secret in it, then apply the rest with `api_key_secret`.
- `deploy/offline/pack.sh <dir>` writes the images, the chart, an installer and checksums into one
  directory. `install.sh <kind cluster>` in that directory checks the sums and installs without
  network access. The installer needs Helm 4.

```bash
uv run mlops export && docker build -t mlops:0.2.0 .
kind create cluster --name mlops && kind load docker-image mlops:0.2.0 --name mlops
helm install mlops deploy/helm/mlops --wait
kubectl port-forward svc/mlops-api 8000:8000
```

CI packs the offline bundle, installs it into a kind cluster and checks that no image is pulled. It
sends a request, waits until Prometheus scrapes both pods and tests the alert rules with
`tests/alerts.yml`. Then it switches on the API key and repeats the check with `tests/smoke.sh`.

## Limits

- Binary classification on tabular data only. Inputs are numbers or fixed categories; missing
  values are rejected.
- The split is random. Data with a time order or several rows per person or machine needs a
  different split in `data.py`, otherwise the test metrics are too good.
- After the data has changed, `mlops report` may score the champion on rows it was trained on.
  Retrain first, or keep a fixed test set.
- Scores are not calibrated. Use them to rank and the threshold to decide.
- The threshold maximises F1. Choose another rule if a miss and a false alarm cost differently.
- The numbers of the example say nothing about real customers; its data follows an invented rule.

## Project layout

```text
src/mlops_template/domain.py   the prediction problem, the only module to replace
src/mlops_template/            data, model, train, bundle, drift, outcomes, api, report, figures, cli
tests/                         tests on invented data, including the path from data to report
results/                       report, tables and figures of the example
deploy/                        Helm chart with Prometheus, Terraform, offline bundle
docs/                          adapting the template, model card, README banner
```

## Development

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

Working rules for people and coding agents are in [AGENTS.md](AGENTS.md), changes in
[CHANGELOG.md](CHANGELOG.md).

## License

MIT, see [LICENSE](LICENSE).
