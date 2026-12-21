"""Model quality on labelled records: what happened, compared with the test split.

``mlops drift`` sees only the inputs. Whether the model still predicts well needs labels, what
actually happened. This module scores labelled records at the served threshold and
compares precision and recall with the test metrics stored in the bundle.

Both sides are shares of a limited number of cases. A metric counts as below only if it falls
short of the test value by more than the uncertainty of the two explains, so that a few unlucky
cases here or a lucky test split do not raise an alarm.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mlops_template.bundle import Bundle
from mlops_template.data import INPUTS
from mlops_template.domain import TARGET
from mlops_template.model import confusion, score

# Precision and recall are shares of counted cases, so they get an interval and a verdict.
COMPARED = ("precision", "recall")
# These need both outcomes and are only shown next to the test value.
OVERALL = ("f1", "pr_auc", "roc_auc")


@dataclass(frozen=True, slots=True)
class Metric:
    """One metric on the labelled records next to its test value.

    ``value`` is None where the records cannot define it; ``interval`` exists for shares only.
    """

    name: str
    value: float | None
    test: float
    interval: tuple[float, float] | None = None
    test_interval: tuple[float, float] | None = None

    @property
    def below(self) -> bool:
        """Whether the value is short of the test value by more than chance explains.

        Newcombe's 95 % interval of the difference of two shares, built from their Wilson
        intervals: below means that even its upper limit is under zero.
        """
        if self.value is None or self.interval is None or self.test_interval is None:
            return False
        spread = math.hypot(self.interval[1] - self.value, self.test - self.test_interval[0])
        return self.value - self.test + spread < 0


@dataclass(frozen=True, slots=True)
class Comparison:
    """Counts at the served threshold and the metrics that follow from them."""

    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int
    metrics: list[Metric]


def wilson(detected: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a share; it stays inside 0..1 and holds up for few cases.

    Raises:
        ValueError: If there is no case to take a share of.
    """
    if total <= 0:
        msg = "a share needs at least one case"
        raise ValueError(msg)
    share = detected / total
    scale = 1 + z**2 / total
    centre = (share + z**2 / (2 * total)) / scale
    half = z * math.sqrt(share * (1 - share) / total + z**2 / (4 * total**2)) / scale
    # At 0 % and 100 % rounding can put a limit just past the share, which is always inside.
    return max(0.0, min(share, centre - half)), min(1.0, max(share, centre + half))


def _shares(counts: dict[str, int]) -> dict[str, tuple[int, int]]:
    """Hits and cases: of the flagged records for precision, of the positives for recall."""
    hits = counts["true_positive"]
    return {
        "precision": (hits, hits + counts["false_positive"]),
        "recall": (hits, hits + counts["false_negative"]),
    }


def _share_metric(name: str, here: tuple[int, int], tested: tuple[int, int], test: float) -> Metric:
    hits, total = here
    test_interval = wilson(*tested) if tested[1] else None
    if not total:
        return Metric(name, None, test, test_interval=test_interval)
    return Metric(name, hits / total, test, wilson(hits, total), test_interval)


def compare(served: Bundle, frame: pd.DataFrame) -> Comparison:
    """Score labelled records at the served threshold and compare them with the test metrics."""
    threshold = served.metadata.threshold
    inputs = frame[list(INPUTS)]
    probability = np.asarray(served.model.predict_proba(inputs))[:, 1]
    flagged = probability >= threshold
    actual = frame[TARGET].to_numpy() == 1
    counts = confusion(actual, flagged)
    test = served.metadata.test_metrics

    here, tested = _shares(counts), _shares(served.metadata.test_counts)
    metrics = [_share_metric(name, here[name], tested[name], test[name]) for name in COMPARED]
    both = actual.any() and not actual.all()
    overall = score(actual, probability, threshold).to_dict() if both else {}
    metrics += [Metric(name, overall.get(name), test[name]) for name in OVERALL]

    return Comparison(**counts, metrics=metrics)


def _bounds(interval: tuple[float, float] | None) -> str:
    return "" if interval is None else f"{interval[0]:.3f}-{interval[1]:.3f}"


def table(comparison: Comparison) -> str:
    """The comparison as plain text for the command line."""
    c = comparison
    lines = [
        f"positives found {c.true_positive}, missed {c.false_negative}, "
        f"false alarms {c.false_positive}, correctly passed {c.true_negative}",
        "",
        f"{'metric':<10} {'here':>6}  {'95 % interval':<13}  {'test':>6}  95 % interval",
    ]
    for m in c.metrics:
        # Four digits as in the bundle; fewer would round its value and ours differently.
        value = "n/a" if m.value is None else f"{m.value:.4f}"
        verdict = "  below" if m.below else ""
        row = (
            f"{m.name:<10} {value:>6}  {_bounds(m.interval):<13}  "
            f"{m.test:>6.4f}  {_bounds(m.test_interval):<13}{verdict}"
        )
        lines.append(row.rstrip())
    return "\n".join(lines)
