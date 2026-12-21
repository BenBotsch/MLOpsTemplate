import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pandas as pd
import pytest

from mlops_template import data, domain
from mlops_template.data import INPUTS, NUMERIC, DatasetError, load, prepare, split
from mlops_template.domain import TARGET
from mlops_template.schema import BaseRecord
from tests.conftest import records

FIRST = NUMERIC[0]


def test_prepare_writes_the_dataset_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(domain, "prepare", lambda path: records(20).to_csv(path, index=False))
    path = prepare(tmp_path / "data")
    path.write_text("kept", encoding="utf-8")

    assert prepare(tmp_path / "data") == path
    assert path.read_text(encoding="utf-8") == "kept"
    assert data.sha256(path) == hashlib.sha256(b"kept").hexdigest()


def test_an_interrupted_prepare_leaves_no_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(path: Path) -> None:
        path.write_text("half", encoding="utf-8")
        raise OSError("connection lost")

    monkeypatch.setattr(domain, "prepare", fail)

    with pytest.raises(OSError, match="connection lost"):
        prepare(tmp_path)
    assert not list(tmp_path.iterdir())


def test_split_is_stratified_and_disjoint() -> None:
    frame = records(2000)

    parts = split(frame)

    sizes = [len(parts.train), len(parts.val), len(parts.test)]
    assert sizes == [1400, 300, 300]
    rate = frame[TARGET].mean()
    for part in (parts.train, parts.val, parts.test):
        assert part[TARGET].mean() == pytest.approx(rate, abs=0.01)
    joined = pd.concat([parts.train, parts.val, parts.test]).sort_values(list(frame.columns))
    expected = frame.sort_values(list(frame.columns))
    assert joined.reset_index(drop=True).equals(expected.reset_index(drop=True))


def test_load_ignores_extra_columns_and_needs_the_target_only_when_labelled(tmp_path: Path) -> None:
    csv = tmp_path / "records.csv"
    records(20).drop(columns=TARGET).assign(note="x").to_csv(csv, index=False)

    assert tuple(load(csv, labelled=False).columns) == INPUTS
    with pytest.raises(DatasetError, match=f"lacks the columns {TARGET}"):
        load(csv)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.drop(columns=[FIRST, TARGET]), f"columns {FIRST}, {TARGET}"),
        (lambda f: f.head(0), "no records"),
        (lambda f: f.assign(**{TARGET: [0, 2, 0]}), f"data row 2: {TARGET} must be 0 or 1"),
        (lambda f: f.assign(**{TARGET: [0, 0, None]}), f"data row 3: {TARGET} must be 0 or 1"),
        (lambda f: f.assign(**{FIRST: ["1", "x", "1"]}), f"data row 2: {FIRST}"),
        (lambda f: f.assign(**{FIRST: [1, 1, None]}), f"data row 3: {FIRST}"),
    ],
)
def test_load_rejects_unusable_files(
    tmp_path: Path, change: Callable[[pd.DataFrame], pd.DataFrame], message: str
) -> None:
    csv = tmp_path / "labelled.csv"
    change(records(3)).to_csv(csv, index=False)

    with pytest.raises(DatasetError, match=message):
        load(csv)


@pytest.mark.parametrize("content", [None, ""])
def test_load_rejects_a_missing_or_blank_file(tmp_path: Path, content: str | None) -> None:
    csv = tmp_path / "labelled.csv"
    if content is not None:
        csv.write_text(content, encoding="utf-8")

    with pytest.raises(DatasetError, match="cannot read"):
        load(csv)


def test_only_an_empty_cell_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Region(BaseRecord):
        region: Literal["NA", "None", "1"]

    monkeypatch.setattr(data, "Record", Region)
    monkeypatch.setattr(data, "INPUTS", ("region",))
    monkeypatch.setattr(data, "CATEGORIES", {"region": ("NA", "None", "1")})
    csv = tmp_path / "records.csv"
    csv.write_text("region\nNA\nNone\n1\n", encoding="utf-8")

    assert load(csv, labelled=False)["region"].tolist() == ["NA", "None", "1"]


def test_split_needs_both_classes_in_every_part() -> None:
    frame = records(100).assign(**{TARGET: [1] * 3 + [0] * 97})

    with pytest.raises(DatasetError, match="too few records of one class"):
        split(frame)
