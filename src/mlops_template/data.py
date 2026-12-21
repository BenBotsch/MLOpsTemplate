"""The dataset: preparing, reading and splitting it.

Training data, labelled outcomes and batches for the drift check are read by the same function
and checked against the same ``Record`` as the input of the API, so training and serving cannot
disagree on what a valid record is.
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pydantic import ValidationError
from sklearn.model_selection import train_test_split

from mlops_template import domain
from mlops_template.domain import TARGET, Record
from mlops_template.schema import category_fields, numeric_fields

CSV_NAME = "dataset.csv"
INPUTS = tuple(Record.model_fields)
NUMERIC = numeric_fields(Record)
CATEGORIES = category_fields(Record)


class DatasetError(Exception):
    """The dataset is missing or has records that the API would reject."""


@dataclass(frozen=True, slots=True)
class Splits:
    """Stratified train, validation and test frames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def prepare(root: Path) -> Path:
    """Let the domain write its dataset into ``root``; an existing file is kept.

    Returns:
        The path of the CSV.
    """
    target = root / CSV_NAME
    if target.is_file():
        return target
    root.mkdir(parents=True, exist_ok=True)
    # Renamed when complete, so an interrupted download is not taken for the dataset.
    temporary = target.with_name(target.name + ".tmp")
    try:
        domain.prepare(temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def sha256(path: Path) -> str:
    """SHA-256 of a dataset file, logged with every training run."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, *, labelled: bool = True) -> pd.DataFrame:
    """Read records from a CSV, by default with their target; other columns are ignored.

    Raises:
        DatasetError: If the file cannot be read, is empty, lacks a column, has a record that the
            API would reject or a label other than 0 or 1.
    """
    try:
        # Only an empty cell is missing, and categories stay text: "NA" or "1" can be a category.
        frame = pd.read_csv(
            path, keep_default_na=False, na_values=[""], dtype=dict.fromkeys(CATEGORIES, str)
        )
    except (OSError, ValueError) as error:
        raise DatasetError(f"cannot read {path}: {error}") from error
    missing = [c for c in (*INPUTS, *((TARGET,) if labelled else ())) if c not in frame.columns]
    if missing:
        raise DatasetError(f"{path} lacks the columns {', '.join(missing)}")
    if frame.empty:
        raise DatasetError(f"{path} has no records")
    records = _validated(path, frame)
    if not labelled:
        return records
    target = pd.to_numeric(frame[TARGET], errors="coerce")
    wrong = ~target.isin([0, 1]).to_numpy()
    if wrong.any():
        row = int(wrong.argmax()) + 1
        raise DatasetError(f"{path}, data row {row}: {TARGET} must be 0 or 1")
    return records.assign(**{TARGET: target.to_numpy().astype(int)})


def _validated(path: Path, frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for row, values in enumerate(frame[list(INPUTS)].to_dict("records"), start=1):
        try:
            records.append(Record.model_validate(values).model_dump())
        except ValidationError as error:
            first = error.errors()[0]
            where = ".".join(str(part) for part in first["loc"]) or "record"
            raise DatasetError(f"{path}, data row {row}: {where}: {first['msg']}") from error
    return pd.DataFrame(records)


def split(frame: pd.DataFrame, seed: int = 0) -> Splits:
    """Split 70/15/15, stratified by the target, so each part has the same share of positives.

    Raises:
        DatasetError: If one class has too few records to appear in every part.
    """
    parts = []
    for size in (0.3, 0.5):
        try:
            part, frame = train_test_split(
                frame, test_size=size, stratify=frame[TARGET], random_state=seed
            )
        except ValueError as error:
            raise DatasetError(f"too few records of one class to split: {error}") from error
        parts.append(part)
    train, val, test = *parts, frame
    return Splits(
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )
