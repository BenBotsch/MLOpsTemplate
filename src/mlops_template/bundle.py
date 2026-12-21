"""The serving bundle: the model, its threshold and the reference for drift checks.

The API and the container read only this directory, so serving needs neither MLflow nor the
training data.
"""

import hashlib
import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, replace
from importlib.metadata import version as installed_version
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io
from sklearn.pipeline import Pipeline

from mlops_template.data import NUMERIC
from mlops_template.model import TRUSTED_TYPES

# skops instead of pickle: loading runs no code beyond the trusted types.
MODEL_FILE = "model.skops"
METADATA_FILE = "metadata.json"
BINS = 10
# What fits, writes and reads the model; another version may fail to load it or score differently.
LIBRARIES = ("numpy", "scikit-learn", "skops")
LOG = logging.getLogger("mlops_template.bundle")


class BundleError(ValueError):
    """A bundle that this version cannot read or whose files do not belong together."""


@dataclass(frozen=True, slots=True)
class Metadata:
    """What the API reports about the model it serves."""

    name: str
    version: str
    run_id: str
    threshold: float
    test_metrics: dict[str, float]
    # Confusion matrix of the test split: the cases behind precision and recall.
    test_counts: dict[str, int]
    # Versions of ``LIBRARIES``: scikit-learn as fitted, the others as the file was written.
    libraries: dict[str, str]
    # Per numeric feature: inner decile edges and the share of training rows in each bin.
    reference: dict[str, dict[str, list[float]]]
    # SHA-256 of the model file, set by :func:`save`.
    model_sha256: str = ""


@dataclass(frozen=True, slots=True)
class Bundle:
    """A loaded model with its metadata."""

    model: Pipeline
    metadata: Metadata


def reference_of(train: pd.DataFrame) -> dict[str, dict[str, list[float]]]:
    """Decile edges and bin shares of each numeric feature in the training data."""
    reference = {}
    for column in NUMERIC:
        values = train[column].to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, BINS + 1)[1:-1]))
        counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
        reference[column] = {
            "edges": [float(e) for e in edges],
            "shares": [float(c) / len(values) for c in counts],
        }
    return reference


def installed_libraries() -> dict[str, str]:
    """The installed version of each of ``LIBRARIES``."""
    return {name: installed_version(name) for name in LIBRARIES}


def _warn_about_libraries(recorded: dict[str, str]) -> None:
    differences = {
        name: {"bundle": recorded.get(name), "installed": installed}
        for name, installed in installed_libraries().items()
        if recorded.get(name) != installed
    }
    if differences:
        LOG.warning(json.dumps({"event": "library_mismatch", "differences": differences}))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_atomic(path: Path, write: Callable[[Path], object]) -> None:
    """Write to a temporary file next to ``path`` and rename it, so no reader sees half a file."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save(directory: Path, model: Pipeline, metadata: Metadata) -> Path:
    """Write the model and its metadata to ``directory``.

    The metadata is written last and records the model's SHA-256, so a write that stops half way
    is detected by :func:`load` instead of serving a model with the wrong metadata.
    """
    directory.mkdir(parents=True, exist_ok=True)
    _write_atomic(directory / MODEL_FILE, lambda path: skops.io.dump(model, path))
    metadata = replace(metadata, model_sha256=_sha256(directory / MODEL_FILE))
    text = json.dumps(asdict(metadata), indent=2) + "\n"
    _write_atomic(directory / METADATA_FILE, lambda path: path.write_text(text, encoding="utf-8"))
    return directory


def load(directory: Path) -> Bundle:
    """Read a bundle written by :func:`save`.

    Library versions other than the recorded ones are logged as a warning, not rejected.

    Raises:
        FileNotFoundError: If the model or its metadata is missing.
        BundleError: If another version wrote the metadata and its fields differ, or if the model
            file does not match its recorded SHA-256.
    """
    content = json.loads((directory / METADATA_FILE).read_text(encoding="utf-8"))
    missing = [field.name for field in fields(Metadata) if field.name not in content]
    if missing:
        msg = (
            f"{directory} lacks {', '.join(missing)}: an older version wrote it, "
            "run `mlops export` again"
        )
        raise BundleError(msg)
    unknown = sorted(set(content) - {field.name for field in fields(Metadata)})
    if unknown:
        msg = f"{directory} has unknown fields {', '.join(unknown)}: a newer version wrote it"
        raise BundleError(msg)
    metadata = Metadata(**content)
    if _sha256(directory / MODEL_FILE) != metadata.model_sha256:
        msg = f"{directory / MODEL_FILE} does not match its recorded SHA-256"
        raise BundleError(msg)
    # Before loading, so the reason is on screen if loading fails.
    _warn_about_libraries(metadata.libraries)
    model = skops.io.load(directory / MODEL_FILE, trusted=TRUSTED_TYPES)
    return Bundle(model, metadata)
