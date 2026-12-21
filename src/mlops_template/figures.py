"""Figures of an evaluation, in a light and a dark theme, for the report and the README.

The style comes from ``figkit``. Every figure is written as ``<name>.svg`` and ``<name>-dark.svg``
with a transparent background. Titles say what is shown, not what was found, because the finding
changes with the data; the numbers in titles and alt texts come from the evaluation.
"""

import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Literal

import figkit
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from figkit import Theme, number
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from mlops_template.domain import SEGMENT
from mlops_template.drift import ALERT, WARN
from mlops_template.outcomes import wilson
from mlops_template.report import LABELS, SHIFTED, TEST_SPLIT, Evaluation

# This module only writes files. The default backend on a desktop opens a window per figure.
matplotlib.use("Agg")

# Colour follows the candidate, not its rank, so it stays the same after a retraining.
CANDIDATE_SLOT = {
    "boosting + features": 0,
    "boosting": 1,
    "logistic + features": 2,
    "logistic": 3,
}
# Slots 2 and 3 have little contrast on a light page and get a second encoding.
LINESTYLE: tuple[str | tuple[float, tuple[float, float]], ...] = ("-", "-", "--", (0, (1, 1.6)))
WIDTH = figkit.WEB_WIDTH

Draw = Callable[[Evaluation, Theme], Figure]


def _axes(height: float, title: str, subtitle: str, theme: Theme) -> tuple[Figure, Axes]:
    figure, ax = plt.subplots(figsize=(WIDTH, height))
    figkit.title(ax, title, theme, subtitle=subtitle)
    return figure, ax


def test_metrics(ev: Evaluation, theme: Theme) -> Figure:
    """Test metrics of the served model with their bootstrap intervals."""
    figure, ax = _axes(
        2.9,
        "Test metrics with 95% bootstrap intervals",
        f"{number(ev.test_rows, ',')} unseen rows, {number(ev.test_positives, ',')} positives.",
        theme,
    )
    figkit.interval_plot(
        ax,
        [i.value for i in ev.intervals],
        [(i.low, i.high) for i in ev.intervals],
        theme,
        names=[LABELS[i.metric] for i in ev.intervals],
        fmt="{:.3f}",
    )
    for y, item in enumerate(ev.intervals):
        interval = f"[{number(item.low, '.2f')}, {number(item.high, '.2f')}]"
        figkit.value(ax, 1.17, y, interval, theme, va="center", color=theme.secondary)
    ax.set_xlim(0, 1.38)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.spines["bottom"].set_bounds(0, 1.0)
    figkit.grid(ax, "x")
    return figure


def pr_curves(ev: Evaluation, theme: Theme) -> Figure:
    """Validation precision-recall curves of the candidates."""
    figure, ax = _axes(
        4.0,
        "Precision and recall of the candidates",
        "Validation split, interpolated precision. The highest PR-AUC is registered.",
        theme,
    )
    for curve in sorted(ev.candidates, key=lambda c: CANDIDATE_SLOT[c.name]):
        slot = CANDIDATE_SLOT[curve.name]
        # Interpolated precision: the best precision at this recall or more, the usual PR view.
        ax.plot(
            curve.recall,
            np.maximum.accumulate(curve.precision),
            color=theme.series[slot],
            drawstyle="steps-post",
            linestyle=LINESTYLE[slot],
            linewidth=1.8,
            label=f"{curve.name}   PR-AUC {number(curve.pr_auc, '.3f')}",
            zorder=4 - slot,
        )
    chance = f"random guess ({number(ev.prevalence, '.1%')} positives)"
    figkit.reference_line(ax, ev.prevalence, chance, theme, axis="y", where=0.01)
    ax.set_xlabel("Recall: share of positives found")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.04)
    figkit.percent(ax, "x")
    figkit.percent(ax, "y")
    figkit.grid(ax, "y")
    # The curves cross the whole plot, so the legend sits below it, in two columns.
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncols=2, handlelength=2.2)
    return figure


def confusion(ev: Evaluation, theme: Theme) -> Figure:
    """Confusion matrix of the test split at the served threshold."""
    c = ev.confusion
    figure, ax = _axes(
        3.4,
        f"{c['true_positive']:,} of {ev.test_positives:,} positives found, "
        f"{c['false_positive']:,} false alarms",
        f"Test split at threshold {number(ev.threshold, '.3f')}, chosen on validation data.",
        theme,
    )
    figure.subplots_adjust(left=0.01, right=0.99, bottom=0.02)
    ax.set_xlim(-0.42, 2)
    ax.set_ylim(0, 2.14)
    ax.axis("off")
    right, wrong = theme.series[0], theme.series[1]
    cells = (
        (0, 1, c["true_negative"], "correctly passed", right),
        (1, 1, c["false_positive"], "false alarms", wrong),
        (0, 0, c["false_negative"], "missed", wrong),
        (1, 0, c["true_positive"], "found", right),
    )
    for col, row, count, meaning, colour in cells:
        ax.add_patch(
            FancyBboxPatch(
                (col + 0.012, row + 0.025),
                0.976,
                0.95,
                boxstyle="round,pad=0,rounding_size=0.04",
                facecolor=colour,
                alpha=0.14,
                edgecolor="none",
            )
        )
        ax.text(
            col + 0.5,
            row + 0.58,
            number(count, ","),
            ha="center",
            va="center",
            fontsize=20,
            fontweight="semibold",
            color=theme.ink,
        )
        ax.text(col + 0.5, row + 0.3, meaning, ha="center", va="center", color=theme.secondary)
    for x, label in ((0.5, "predicted: negative"), (1.5, "predicted: positive")):
        ax.text(x, 2.03, label, ha="center", va="bottom", color=theme.secondary)
    for y, label in ((1.5, "actual:\nnegative"), (0.5, "actual:\npositive")):
        ax.text(-0.04, y, label, ha="right", va="center", color=theme.secondary)
    return figure


def _at_threshold(ev: Evaluation) -> dict[str, float]:
    """Precision, recall and F1 on validation at the served threshold."""
    sweep = ev.sweep
    return {
        key: float(np.interp(ev.threshold, sweep["threshold"], sweep[key]))
        for key in ("precision", "recall", "f1")
    }


def threshold_sweep(ev: Evaluation, theme: Theme) -> Figure:
    """Precision, recall and F1 over the threshold, on validation."""
    figure, ax = _axes(
        3.6,
        "The threshold trades missed positives against false alarms",
        "Validation split. Serving uses the threshold with the highest F1.",
        theme,
    )
    for slot, (key, at) in enumerate(_at_threshold(ev).items()):
        ax.plot(ev.sweep["threshold"], ev.sweep[key], color=theme.series[slot], label=LABELS[key])
        ax.plot(
            ev.threshold,
            at,
            "o",
            markersize=7,
            color=theme.series[slot],
            markeredgecolor=theme.surface,
            markeredgewidth=1.5,
            zorder=4,
        )
    label = f"served: {number(ev.threshold, '.3f')}"
    side: Literal["left", "right"] = "left" if ev.threshold > 0.5 else "right"
    figkit.reference_line(ax, ev.threshold, label, theme, side=side)
    ax.set_xlabel("Decision threshold on the probability")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.04)
    figkit.percent(ax)
    figkit.grid(ax, "y")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncols=3)
    return figure


def segments(ev: Evaluation, theme: Theme) -> Figure:
    """Recall per segment on the test split, with Wilson intervals."""
    figure, ax = _axes(
        1.4 + 0.4 * len(ev.segments),
        f"Recall by {SEGMENT}",
        "Share of the test positives that are flagged, with 95% Wilson interval.",
        theme,
    )
    # A segment without a case keeps its row, so the figure lists every value.
    figkit.interval_plot(
        ax,
        [s.detected / s.total if s.total else math.nan for s in ev.segments],
        [wilson(s.detected, s.total) if s.total else (math.nan, math.nan) for s in ev.segments],
        theme,
        names=[s.segment for s in ev.segments],
        fmt="{:.0%}",
    )
    for y, s in enumerate(ev.segments):
        count = f"{s.detected} of {s.total}" if s.total else "no case"
        figkit.value(ax, 1.17, y, count, theme, va="center", color=theme.secondary)
    ax.set_xlim(0, 1.38)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.spines["bottom"].set_bounds(0, 1.0)
    figkit.percent(ax, "x")
    figkit.grid(ax, "x")
    return figure


def importance(ev: Evaluation, theme: Theme) -> Figure:
    """Permutation importance of the raw inputs."""
    items = list(reversed(ev.importance))
    figure, ax = _axes(
        1.2 + 0.3 * len(items),
        "Which inputs the model relies on",
        "Drop in test PR-AUC when one input is shuffled (mean ± sd over 10 repeats).",
        theme,
    )
    rows = range(len(items))
    ax.barh(rows, [i.mean for i in items], height=0.56, color=theme.series[0])
    ax.errorbar(
        [i.mean for i in items],
        rows,
        xerr=[i.std for i in items],
        fmt="none",
        ecolor=theme.ink,
        elinewidth=1,
        capsize=3,
    )
    # An input that does not help can have a drop just below zero.
    reach = max(0.01, *(i.mean + i.std for i in items))
    for y, item in enumerate(items):
        x = max(item.mean + item.std, 0) + reach * 0.03
        figkit.value(ax, x, y, number(item.mean, ".2f"), theme, va="center")
    ax.set_yticks(rows, [i.feature for i in items])
    ax.set_xlim(min(0, *(i.mean - i.std for i in items)), reach * 1.15)
    figkit.category_axis(ax, "y")
    figkit.grid(ax, "x")
    return figure


def drift(ev: Evaluation, theme: Theme) -> Figure:
    """PSI per input for the test split and for the shifted copy, on a log scale."""
    test, shifted = ev.drift[TEST_SPLIT], ev.drift[SHIFTED]
    inputs = sorted(test, key=lambda name: shifted[name])
    figure, ax = _axes(
        1.6 + 0.3 * len(inputs),
        "Drift check with and without a shifted input",
        "Population stability index per input against the training data, log scale.",
        theme,
    )
    values = [*test.values(), *shifted.values()]
    low = min(0.002, min((v for v in values if v > 0), default=1.0) / 1.5)
    high = max(1.0, max(values) * 2)
    figkit.zone(ax, WARN, ALERT, f"warn ≥ {WARN:g}", theme)
    figkit.zone(ax, ALERT, high, f"alert ≥ {ALERT:g}", theme, status="critical")
    for y, name in enumerate(inputs):
        # A PSI of 0 has no place on a log axis; it is drawn at the left edge.
        before, after = max(test[name], low), max(shifted[name], low)
        if after > before * 1.05:
            ax.plot([before, after], [y, y], color=theme.muted, linewidth=1, linestyle=(0, (2, 2)))
        ax.plot(
            before,
            y,
            "o",
            markersize=11,
            markerfacecolor="none",
            markeredgecolor=theme.series[0],
            markeredgewidth=2,
            zorder=3,
            label=TEST_SPLIT if y == 0 else None,
        )
        ax.plot(
            after,
            y,
            "o",
            markersize=6,
            color=theme.status["critical"] if after > ALERT else theme.ink,
            zorder=4,
            label=SHIFTED if y == 0 else None,
        )
    ax.set_xscale("log")
    ax.set_xlim(low / 1.4, high)  # Room for a whole marker at the lowest value.
    ax.xaxis.set_major_locator(FixedLocator([0.003, 0.01, 0.03, WARN, ALERT, 1.0]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(range(len(inputs)), inputs)
    ax.set_ylim(-0.6, len(inputs) - 0.2)
    figkit.category_axis(ax, "y")
    figkit.grid(ax, "x")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.12), ncols=2, handletextpad=0.4)
    return figure


def _alt_metrics(ev: Evaluation) -> str:
    values = ", ".join(f"{LABELS[i.metric]} {i.value:.3f}" for i in ev.intervals)
    return f"Test metrics with 95% bootstrap intervals: {values}."


def _alt_pr(ev: Evaluation) -> str:
    ranked = sorted(ev.candidates, key=lambda c: c.pr_auc, reverse=True)
    values = ", ".join(f"{c.name} {c.pr_auc:.3f}" for c in ranked)
    return f"Precision-recall curves on validation data, PR-AUC: {values}."


def _alt_confusion(ev: Evaluation) -> str:
    c = ev.confusion
    return (
        f"Confusion matrix on {ev.test_rows:,} test rows: {c['true_positive']:,} positives found, "
        f"{c['false_negative']:,} missed, {c['false_positive']:,} false alarms, "
        f"{c['true_negative']:,} correctly passed."
    )


def _alt_threshold(ev: Evaluation) -> str:
    at = _at_threshold(ev)
    return (
        f"Precision, recall and F1 over the decision threshold. The served threshold "
        f"{ev.threshold:.3f} has precision {at['precision']:.2f}, recall {at['recall']:.2f} and "
        f"F1 {at['f1']:.2f} on validation."
    )


def _alt_segments(ev: Evaluation) -> str:
    values = ", ".join(f"{s.segment} {s.detected} of {s.total}" for s in ev.segments)
    return f"Positives found by {SEGMENT}: {values}."


def _alt_importance(ev: Evaluation) -> str:
    values = ", ".join(f"{i.feature} {i.mean:.2f}" for i in ev.importance)
    return f"Permutation importance as drop in test PR-AUC: {values}."


def _alt_drift(ev: Evaluation) -> str:
    name, worst = max(ev.drift[SHIFTED].items(), key=lambda item: item[1])
    level = "alert" if worst > ALERT else "warning" if worst > WARN else "no warning"
    return (
        f"Population stability index per input: at most {max(ev.drift[TEST_SPLIT].values()):.3f} "
        f"on the test split; with {SHIFTED} the highest is {worst:.2f} for {name}, {level}."
    )


# name -> (draw, alt text)
FIGURES: dict[str, tuple[Draw, Callable[[Evaluation], str]]] = {
    "test-metrics": (test_metrics, _alt_metrics),
    "pr-curves": (pr_curves, _alt_pr),
    "confusion": (confusion, _alt_confusion),
    "threshold": (threshold_sweep, _alt_threshold),
    "segments": (segments, _alt_segments),
    "importance": (importance, _alt_importance),
    "drift": (drift, _alt_drift),
}


def _shown(ev: Evaluation) -> list[str]:
    return [name for name in FIGURES if name != "segments" or ev.segments]


def render(ev: Evaluation, directory: Path) -> list[Path]:
    """Write all figures in both themes to ``directory`` and return the files."""
    written = []
    for name in _shown(ev):
        written += figkit.render(directory, name, partial(FIGURES[name][0], ev), (figkit.SVG,))
    return written


def markup(ev: Evaluation, directory: str = "figures") -> str:
    """The figures as Markdown, each following the reader's light or dark theme."""
    blocks = [
        f'<picture>\n  <source media="(prefers-color-scheme: dark)" '
        f'srcset="{directory}/{name}-dark.svg">\n'
        f'  <img src="{directory}/{name}.svg" alt="{FIGURES[name][1](ev)}">\n</picture>\n'
        for name in _shown(ev)
    ]
    return "\n".join(blocks)
