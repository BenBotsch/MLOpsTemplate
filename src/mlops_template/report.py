"""Evaluation of the served model beyond the headline metrics.

Everything here is computed from the exported bundle and the dataset, so ``mlops report`` can
regenerate every number. The test split is scored with the bundle's threshold, which was chosen on
validation data; nothing here tunes on the test split.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve

from mlops_template import domain, drift
from mlops_template.api import create_app
from mlops_template.bundle import Bundle
from mlops_template.data import CATEGORIES, INPUTS, Splits, split
from mlops_template.domain import DRIFT_INPUT, DRIFT_OFFSET, SEGMENT, TARGET
from mlops_template.model import CANDIDATES, build, candidate_name, confusion, score

METRICS = ("pr_auc", "roc_auc", "precision", "recall", "f1")
RESAMPLES = 1000
# Keys of ``Evaluation.drift``: the unchanged test split and the same rows with one shifted input.
TEST_SPLIT = "test split"
SHIFTED = f"{DRIFT_INPUT} {DRIFT_OFFSET:+g}"

Floats = list[float]


@dataclass(frozen=True, slots=True)
class Curve:
    """Precision over recall of one candidate on validation."""

    name: str
    pr_auc: float
    recall: Floats
    precision: Floats


@dataclass(frozen=True, slots=True)
class Interval:
    """A test metric with its 95 % bootstrap interval."""

    metric: str
    value: float
    low: float
    high: float


@dataclass(frozen=True, slots=True)
class SegmentRecall:
    """How many positives of one segment of the test split the model flags."""

    segment: str
    detected: int
    total: int


@dataclass(frozen=True, slots=True)
class Importance:
    """Mean drop of test PR-AUC when one input column is shuffled."""

    feature: str
    mean: float
    std: float


@dataclass(frozen=True, slots=True)
class Latency:
    """In-process latency of ``/predict``, in milliseconds."""

    batch: int
    median_ms: float
    p95_ms: float


@dataclass(slots=True)
class Evaluation:
    """Everything the report shows."""

    model_version: str
    threshold: float
    test_rows: int
    test_positives: int
    candidates: list[Curve]
    prevalence: float
    sweep: dict[str, Floats]
    confusion: dict[str, int]
    intervals: list[Interval]
    segments: list[SegmentRecall]
    importance: list[Importance]
    drift: dict[str, dict[str, float]]
    latency: list[Latency] = field(default_factory=list)

    def summary(self) -> dict[str, object]:
        """The evaluation without the curves, for ``results/report.json``."""
        out = asdict(self)
        out["candidates"] = {c.name: round(c.pr_auc, 4) for c in self.candidates}
        out.pop("sweep")
        return out


def _probability(model: object, frame: pd.DataFrame) -> npt.NDArray[np.float64]:
    inputs = frame.drop(columns=[TARGET])
    return np.asarray(model.predict_proba(inputs))[:, 1]  # type: ignore[attr-defined]


def _rounded(values: npt.ArrayLike, digits: int = 4) -> Floats:
    return [round(float(v), digits) for v in np.asarray(values)]


def candidate_curves(splits: Splits, seed: int = 0) -> list[Curve]:
    """Refit the training candidates and return their validation PR curves.

    The fits are deterministic, so these are the curves of the runs that ``mlops train`` logged.
    """
    features = splits.train.drop(columns=[TARGET])
    curves = []
    for kind, engineered in CANDIDATES:
        model = build(kind, engineered=engineered, seed=seed).fit(features, splits.train[TARGET])
        probability = _probability(model, splits.val)
        precision, recall, _ = precision_recall_curve(splits.val[TARGET], probability)
        pr_auc = score(splits.val[TARGET], probability, 0.5).pr_auc
        name = candidate_name(kind, engineered=engineered)
        curves.append(Curve(name, pr_auc, _rounded(recall), _rounded(precision)))
    return curves


def threshold_sweep(
    truth: npt.ArrayLike, probability: npt.NDArray[np.float64]
) -> dict[str, Floats]:
    """Precision, recall and F1 over the decision threshold."""
    precision, recall, thresholds = precision_recall_curve(truth, probability)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "threshold": _rounded(thresholds),
        "precision": _rounded(precision),
        "recall": _rounded(recall),
        "f1": _rounded(f1),
    }


def bootstrap(
    truth: npt.ArrayLike,
    probability: npt.NDArray[np.float64],
    threshold: float,
    resamples: int = RESAMPLES,
    seed: int = 0,
) -> list[Interval]:
    """95 % percentile intervals of the test metrics, resampled within each class.

    Resampling within each class keeps the number of positives fixed, so every resample has
    positives to find and the PR-AUC stays defined.
    """
    actual = np.asarray(truth).astype(bool)
    positives, negatives = np.flatnonzero(actual), np.flatnonzero(~actual)
    rng = np.random.default_rng(seed)
    samples = {m: np.empty(resamples) for m in METRICS}
    for i in range(resamples):
        rows = np.concatenate(
            [
                rng.choice(positives, len(positives)),
                rng.choice(negatives, len(negatives)),
            ]
        )
        scores = asdict(score(actual[rows], probability[rows], threshold))
        for metric in METRICS:
            samples[metric][i] = scores[metric]
    point = asdict(score(actual, probability, threshold))
    # Six digits, so that the three-digit tables never round an already rounded value.
    return [
        Interval(
            metric,
            round(point[metric], 6),
            round(float(np.quantile(samples[metric], 0.025)), 6),
            round(float(np.quantile(samples[metric], 0.975)), 6),
        )
        for metric in METRICS
    ]


def segment_recall(test: pd.DataFrame, flagged: npt.NDArray[np.bool_]) -> list[SegmentRecall]:
    """Share of the positives that the model flags, per value of the domain's ``SEGMENT``."""
    if SEGMENT is None:
        return []
    actual = test[TARGET].to_numpy() == 1
    out = []
    for value in CATEGORIES[SEGMENT]:
        rows = actual & (test[SEGMENT] == value).to_numpy()
        out.append(SegmentRecall(value, int(flagged[rows].sum()), int(rows.sum())))
    return out


def importance(
    served: Bundle, test: pd.DataFrame, repeats: int = 10, seed: int = 0
) -> list[Importance]:
    """Permutation importance of the raw inputs, as the drop in test PR-AUC, largest first.

    The engineered features are computed inside the pipeline, so shuffling a raw input also
    breaks every feature derived from it.
    """
    inputs = test.drop(columns=[TARGET])
    result = permutation_importance(
        served.model,
        inputs,
        test[TARGET],
        scoring="average_precision",
        n_repeats=repeats,
        random_state=seed,
    )
    items = [
        Importance(column, round(float(m), 4), round(float(s), 4))
        for column, m, s in zip(
            inputs.columns, result.importances_mean, result.importances_std, strict=True
        )
    ]
    return sorted(items, key=lambda i: i.mean, reverse=True)


def drift_demo(served: Bundle, test: pd.DataFrame) -> dict[str, dict[str, float]]:
    """PSI per input of the unchanged test split and of the same rows with one shifted input."""
    shifted = test.assign(**{DRIFT_INPUT: test[DRIFT_INPUT] + DRIFT_OFFSET})
    reference = served.metadata.reference
    return {
        name: {d.feature: d.psi for d in drift.report(reference, frame)}
        for name, frame in ((TEST_SPLIT, test), (SHIFTED, shifted))
    }


def latency(served: Bundle, test: pd.DataFrame, repeats: int = 50) -> list[Latency]:
    """Median and 95th percentile of ``/predict`` in process, for one record and for 1,000.

    This measures validation, the model and serialisation, without network or server overhead.
    """
    client = TestClient(create_app(served))
    records = test[list(INPUTS)].to_dict("records")
    out = []
    for batch in (1, 1000):
        body = {"records": [records[i % len(records)] for i in range(batch)]}
        client.post("/predict", json=body)  # warm-up
        timings = []
        for _ in range(repeats):
            start = time.perf_counter()
            client.post("/predict", json=body).raise_for_status()
            timings.append((time.perf_counter() - start) * 1000)
        out.append(
            Latency(
                batch,
                round(float(np.median(timings)), 2),
                round(float(np.quantile(timings, 0.95)), 2),
            )
        )
    return out


def evaluate(
    frame: pd.DataFrame, served: Bundle, *, seed: int = 0, resamples: int = RESAMPLES
) -> Evaluation:
    """Evaluate the served model on the test split of ``frame``."""
    splits = split(frame)
    test, val = splits.test, splits.val
    threshold = served.metadata.threshold
    probability = _probability(served.model, test)
    flagged = probability >= threshold
    actual = test[TARGET].to_numpy() == 1
    return Evaluation(
        model_version=served.metadata.version,
        threshold=round(threshold, 4),
        test_rows=len(test),
        test_positives=int(actual.sum()),
        candidates=candidate_curves(splits, seed),
        prevalence=round(float(val[TARGET].mean()), 4),
        sweep=threshold_sweep(val[TARGET], _probability(served.model, val)),
        confusion=confusion(actual, flagged),
        intervals=bootstrap(test[TARGET], probability, threshold, resamples, seed),
        segments=segment_recall(test, flagged),
        importance=importance(served, test, seed=seed),
        drift=drift_demo(served, test),
    )


RANGE = chr(0x2013)  # en dash between the ends of an interval, without spaces
LABELS = {
    "pr_auc": "PR-AUC",
    "roc_auc": "ROC-AUC",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
}


def tables(evaluation: Evaluation) -> str:
    """The results as Markdown tables."""
    lines = [
        f"Test split: {evaluation.test_rows:,} rows, {evaluation.test_positives} positives, "
        f"threshold {evaluation.threshold:.3f}, {RESAMPLES:,} stratified bootstrap resamples.",
        "",
        "| Metric | Test | 95 % interval |",
        "| --- | ---: | ---: |",
    ]
    lines += [
        f"| {LABELS[i.metric]} | {i.value:.3f} | {i.low:.3f}{RANGE}{i.high:.3f} |"
        for i in evaluation.intervals
    ]
    c = evaluation.confusion
    lines += [
        "",
        "| | Flagged | Not flagged |",
        "| --- | ---: | ---: |",
        f"| Positive | {c['true_positive']:,} | {c['false_negative']:,} |",
        f"| Negative | {c['false_positive']:,} | {c['true_negative']:,} |",
    ]
    if evaluation.segments:
        lines += ["", f"| `{SEGMENT}` | Detected | Recall |", "| --- | ---: | ---: |"]
        lines += [
            f"| {s.segment} | {s.detected} of {s.total} | "
            f"{f'{s.detected / s.total:.0%}' if s.total else 'n/a'} |"
            for s in evaluation.segments
        ]
    lines += ["", "| Input | PR-AUC drop when shuffled |", "| --- | ---: |"]
    lines += [f"| `{i.feature}` | {i.mean:.3f} ± {i.std:.3f} |" for i in evaluation.importance]
    if evaluation.latency:
        lines += ["", "| Batch of `/predict` | Median | p95 |", "| ---: | ---: | ---: |"]
        lines += [
            f"| {lat.batch:,} | {lat.median_ms:.1f} ms | {lat.p95_ms:.1f} ms |"
            for lat in evaluation.latency
        ]
    return "\n".join(lines) + "\n"


def write(evaluation: Evaluation, directory: Path, pictures: str = "") -> list[Path]:
    """Write ``report.json`` and ``report.md`` into ``directory``.

    Args:
        evaluation: The results.
        directory: Where to write; it is created if needed.
        pictures: Markdown of the figures, which follows the tables.
    """
    directory.mkdir(parents=True, exist_ok=True)
    summary = directory / "report.json"
    summary.write_text(
        json.dumps(evaluation.summary(), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    title = f"# Report: {domain.NAME}\n\nGenerated by `mlops report`, do not edit.\n\n"
    markdown = directory / "report.md"
    text = title + tables(evaluation) + (f"\n{pictures}" if pictures else "")
    markdown.write_text(text, encoding="utf-8", newline="\n")
    return [summary, markdown]
