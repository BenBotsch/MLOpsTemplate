"""Tests of the example domain. Replace them together with ``domain.py``."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from mlops_template import domain
from mlops_template.data import load
from tests.conftest import RECORD


def test_engineered_features() -> None:
    frame = domain.generate(1).assign(
        monthly_fee=42.0, usage_hours=20.0, support_calls=3.0, tenure_months=11.0
    )

    row = domain.add_features(frame).iloc[0]

    assert row["fee_per_hour"] == pytest.approx(2)
    assert row["calls_per_month"] == pytest.approx(0.25)


@pytest.mark.parametrize(
    "change", [{"contract": "weekly"}, {"monthly_fee": -1}, {"late_payments": 13}]
)
def test_impossible_customers_are_rejected(change: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        domain.Record.model_validate(RECORD | change)


def test_the_dataset_is_reproducible_and_valid(tmp_path: Path) -> None:
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    domain.prepare(first)
    domain.prepare(second)

    frame = load(first)

    assert first.read_bytes() == second.read_bytes()
    assert len(frame) == 6_000
    assert 0.05 < frame[domain.TARGET].mean() < 0.25
