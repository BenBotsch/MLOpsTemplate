# Model card: customer churn (example)

The numbers are in [results/report.md](../results/report.md) and
[results/training.json](../results/training.json). Replace this text for your own model and keep the
sections.

## Purpose

Shows the lifecycle of a classifier on generated customers. Not meant for any decision about real
customers. *For your model: who uses the score for what, and what is out of scope?*

## Model

Logistic regression or gradient boosting (scikit-learn), each with and without the engineered
features. The candidate with the highest validation PR-AUC is registered; the threshold has the
highest F1 on validation.

## Data

6,000 generated customers, split 70/15/15 with seed 0 and stratified by the target. The chance to
cancel follows a fixed rule plus random noise, see `generate` in
[`domain.py`](../src/mlops_template/domain.py). *For your model: source, licence, period, how the
label is made, personal data.*

## Metrics

Scored once on the test split, with 95 % bootstrap intervals. The report also splits recall by
contract. *For your model: which error costs more, and is the threshold chosen for it?*

## Limitations

- Generated data: the scores show that the pipeline works, nothing else.
- The probabilities are not calibrated.
- *For your model: groups with few cases, known blind spots, feedback loops.*

## Monitoring

`mlops drift` covers the inputs, `mlops evaluate` the predictions once labels exist. *For your model:
who runs both how often, and what happens on exit status 3?*
