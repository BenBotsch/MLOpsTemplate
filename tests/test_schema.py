"""The contract between the domain and the rest of the package."""

from typing import Literal

import numpy as np
import pytest
from pydantic import ValidationError

from mlops_template import domain
from mlops_template.data import CATEGORIES, INPUTS, NUMERIC
from mlops_template.schema import BaseRecord, category_fields, numeric_fields
from tests.conftest import RECORD, records


class Example(BaseRecord):
    size: float
    colour: Literal["red", "blue"]
    weight: float


def test_inputs_follow_from_the_fields() -> None:
    assert numeric_fields(Example) == ("size", "weight")
    assert category_fields(Example) == {"colour": ("red", "blue")}


@pytest.mark.parametrize("annotation", [int, str, Literal[1, 2], float | None])
def test_other_field_types_are_an_error(annotation: object) -> None:
    record = type("Bad", (BaseRecord,), {"__annotations__": {"field": annotation}})

    with pytest.raises(TypeError, match=r"Bad\.field"):
        numeric_fields(record)


@pytest.mark.parametrize(
    "values",
    [
        {"size": float("nan"), "colour": "red", "weight": 1},
        {"size": float("inf"), "colour": "red", "weight": 1},
        {"size": 1, "colour": "red", "weight": 1, "extra": 1},
    ],
)
def test_records_reject_nan_infinity_and_unknown_fields(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Example.model_validate(values)


def test_the_domain_fits_together() -> None:
    frame = records(50)

    assert set(NUMERIC) | set(CATEGORIES) == set(INPUTS) == set(RECORD)
    assert set(frame.columns) == {*INPUTS, domain.TARGET}
    assert domain.TARGET not in INPUTS
    assert domain.DRIFT_INPUT in NUMERIC
    assert domain.SEGMENT is None or domain.SEGMENT in CATEGORIES


def test_engineered_features_are_added_without_changing_the_input() -> None:
    frame = records(50)
    before = frame.copy()

    added = domain.add_features(frame)

    assert frame.equals(before)
    assert set(added.columns) - set(frame.columns) == set(domain.ENGINEERED)
    assert np.isfinite(added[list(domain.ENGINEERED)].to_numpy()).all()
