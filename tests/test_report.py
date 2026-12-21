import json
import re
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from figkit.check import check

from mlops_template import bundle, drift, figures, report
from mlops_template.data import CATEGORIES, INPUTS
from mlops_template.domain import DRIFT_INPUT, SEGMENT, TARGET
from tests.conftest import records

needs_segment = pytest.mark.skipif(SEGMENT is None, reason="the domain has no segment")


@pytest.fixture(scope="module")
def evaluation(served: bundle.Bundle) -> report.Evaluation:
    return report.evaluate(records(1500), served, resamples=200)


def test_confusion_and_intervals_describe_the_test_split(evaluation: report.Evaluation) -> None:
    c = evaluation.confusion

    assert sum(c.values()) == evaluation.test_rows == 225
    assert c["true_positive"] + c["false_negative"] == evaluation.test_positives
    assert [i.metric for i in evaluation.intervals] == list(report.METRICS)
    for interval in evaluation.intervals:
        assert 0 <= interval.low <= interval.value <= interval.high <= 1


@needs_segment
def test_segments_count_only_positives() -> None:
    segment = str(SEGMENT)
    first, second, *rest = CATEGORIES[segment]
    test = pd.DataFrame({TARGET: [1, 1, 1, 0], segment: [first, first, second, second]})
    flagged = np.array([True, False, True, True])

    rows = {s.segment: (s.detected, s.total) for s in report.segment_recall(test, flagged)}

    assert rows == {first: (1, 2), second: (1, 1), **dict.fromkeys(rest, (0, 0))}


@needs_segment
def test_segments_add_up_to_the_confusion_matrix(evaluation: report.Evaluation) -> None:
    assert sum(s.total for s in evaluation.segments) == evaluation.test_positives
    assert sum(s.detected for s in evaluation.segments) == evaluation.confusion["true_positive"]


def test_the_shifted_input_has_the_worst_drift(evaluation: report.Evaluation) -> None:
    shifted = evaluation.drift[report.SHIFTED]

    assert max(shifted, key=lambda f: shifted[f]) == DRIFT_INPUT
    assert shifted[DRIFT_INPUT] > drift.ALERT
    assert set(evaluation.drift[report.TEST_SPLIT]) == set(shifted)


def test_importance_covers_every_raw_input(evaluation: report.Evaluation) -> None:
    assert sorted(i.feature for i in evaluation.importance) == sorted(INPUTS)


def test_bootstrap_is_reproducible() -> None:
    rng = np.random.default_rng(0)
    truth = rng.random(400) < 0.1
    probability = np.clip(truth * 0.6 + rng.random(400) * 0.5, 0, 1)

    first = report.bootstrap(truth, probability, 0.5, resamples=100, seed=1)

    assert first == report.bootstrap(truth, probability, 0.5, resamples=100, seed=1)


def test_tables_round_the_point_estimate_only_once() -> None:
    # 37 of 51 is 0.72549..., which rounds to 0.725; rounding 0.7255 again would give 0.726.
    truth = np.array([True] * 51 + [False] * 49)
    probability = np.array([0.9] * 37 + [0.1] * 14 + [0.1] * 49)

    recall = next(
        i for i in report.bootstrap(truth, probability, 0.5, resamples=10) if i.metric == "recall"
    )

    assert f"{recall.value:.3f}" == "0.725"


def test_written_summary_and_tables(evaluation: report.Evaluation, tmp_path: Path) -> None:
    evaluation.latency = [report.Latency(1, 1.5, 2.0)]

    summary, tables = report.write(evaluation, tmp_path, "PICTURES")

    data = json.loads(summary.read_text(encoding="utf-8"))
    assert "sweep" not in data
    assert set(data["candidates"]) == set(c.name for c in evaluation.candidates)
    text = tables.read_text(encoding="utf-8")
    assert "| PR-AUC |" in text
    assert (f"| `{SEGMENT}` | Detected | Recall |" in text) == (SEGMENT is not None)
    assert text.endswith("PICTURES")
    assert "| 1 | 1.5 ms | 2.0 ms |" in text


def test_latency_measures_both_batch_sizes(served: bundle.Bundle) -> None:
    timings = report.latency(served, records(50), repeats=2)

    assert [t.batch for t in timings] == [1, 1000]
    assert all(0 < t.median_ms <= t.p95_ms for t in timings)


def test_figures_need_no_window_system() -> None:
    assert matplotlib.get_backend().lower() == "agg"


def test_figures_are_written_in_both_themes_and_shown_in_the_report(
    evaluation: report.Evaluation, tmp_path: Path
) -> None:
    written = figures.render(evaluation, tmp_path / "figures")
    markup = figures.markup(evaluation)

    expected = [n for n in figures.FIGURES if n != "segments" or SEGMENT is not None]
    names = {p.name for p in written}
    assert names == {f"{n}{suffix}.svg" for n in expected for suffix in ("", "-dark")}
    shown = re.findall(r'(?:src|srcset)="([^"]+)"', markup)
    assert {(tmp_path / path).resolve() for path in shown} == {p.resolve() for p in written}
    assert all(re.findall(r'alt="([^"]*)"', markup))
    assert not [f for f in check(tmp_path / "figures")]


def test_a_domain_without_segments_has_no_segment_figure(evaluation: report.Evaluation) -> None:
    without = replace(evaluation, segments=[])

    assert "segments" not in figures.markup(without)
    assert "Detected" not in report.tables(without)
