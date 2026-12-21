from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mlops_template.bundle import Bundle, reference_of
from mlops_template.cli import EXIT_FINDING, main
from mlops_template.data import NUMERIC
from mlops_template.domain import DRIFT_INPUT
from mlops_template.drift import ALERT, MIN_BATCH, WARN, psi, report
from tests.conftest import records

SHIFTED = DRIFT_INPUT


def shifted(frame: pd.DataFrame, deviations: float) -> pd.DataFrame:
    return frame.assign(**{SHIFTED: frame[SHIFTED] + deviations * frame[SHIFTED].std()})


def test_same_distribution_is_stable_and_a_shift_alerts() -> None:
    reference = reference_of(records(5000, seed=0))
    current = shifted(records(2000, seed=1), 2)

    items = report(reference, current)

    assert (items[0].feature, items[0].level) == (SHIFTED, "alert")
    assert items[0].psi > ALERT
    assert all(d.psi < WARN for d in items[1:])


def test_values_outside_every_bin_stay_finite() -> None:
    reference = {"edges": [1.0, 2.0], "shares": [0.0, 0.5, 0.5]}

    value = psi(reference, np.array([5.0, 6.0]))

    assert np.isfinite(value) and value > ALERT


def test_the_smallest_batch_without_drift_does_not_warn() -> None:
    reference = reference_of(records(4200, seed=0))

    worst = [report(reference, records(MIN_BATCH, seed=seed))[0].psi for seed in range(1, 51)]

    assert max(worst) < WARN


def test_cli_rejects_a_batch_below_the_minimum(tmp_path: Path) -> None:
    csv = tmp_path / "records.csv"
    records(MIN_BATCH - 1).to_csv(csv, index=False)

    with pytest.raises(SystemExit, match=f"at least {MIN_BATCH} records"):
        main(["drift", str(csv)])


def test_cli_reports_the_psi_of_every_numeric_input(
    tmp_path: Path, bundle_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "records.csv"
    records(MIN_BATCH).assign(note="x").to_csv(csv, index=False)

    main(["drift", str(csv), "--bundle", str(bundle_dir)])

    lines = capsys.readouterr().out.splitlines()
    assert sorted(line.split()[0] for line in lines) == sorted(NUMERIC)


def test_cli_rejects_records_the_api_would_reject(tmp_path: Path) -> None:
    csv = tmp_path / "records.csv"
    records(MIN_BATCH).assign(**{SHIFTED: "x"}).to_csv(csv, index=False)

    with pytest.raises(SystemExit, match=f"data row 1: {SHIFTED}"):
        main(["drift", str(csv)])


@pytest.mark.parametrize("level", ["warn", "alert"])
def test_cli_exits_with_its_own_status_on_an_alert_only(
    tmp_path: Path,
    served: Bundle,
    bundle_dir: Path,
    capsys: pytest.CaptureFixture[str],
    level: str,
) -> None:
    # The smallest shift that reaches the level, whatever the distribution of the input.
    frames = (shifted(records(MIN_BATCH), step / 20) for step in range(1, 100))
    reference = served.metadata.reference
    frame = next(f for f in frames if report(reference, f)[0].level == level)
    csv = tmp_path / "records.csv"
    frame.to_csv(csv, index=False)

    try:
        main(["drift", str(csv), "--bundle", str(bundle_dir)])
        status: str | int | None = 0
    except SystemExit as stopped:
        status = stopped.code

    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith(SHIFTED)
    assert first.endswith(level)
    assert status == (EXIT_FINDING if level == "alert" else 0)
