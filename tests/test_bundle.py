import json
from pathlib import Path

import pytest

from mlops_template import bundle


def _copy(served: bundle.Bundle, tmp_path: Path) -> Path:
    bundle.save(tmp_path, served.model, served.metadata)
    return tmp_path


def test_save_records_the_hash_and_leaves_no_temporary_file(
    served: bundle.Bundle, tmp_path: Path
) -> None:
    directory = _copy(served, tmp_path)
    assert len(bundle.load(directory).metadata.model_sha256) == 64
    assert not list(directory.glob("*.tmp"))


def test_a_failed_write_keeps_the_previous_bundle(
    served: bundle.Bundle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _copy(served, tmp_path)

    def fail(_model: object, path: Path) -> None:
        path.write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr("skops.io.dump", fail)
    with pytest.raises(OSError, match="disk full"):
        bundle.save(directory, served.model, served.metadata)
    bundle.load(directory)
    assert not list(directory.glob("*.tmp"))


def test_load_rejects_a_changed_model_file(served: bundle.Bundle, tmp_path: Path) -> None:
    directory = _copy(served, tmp_path)
    with (directory / bundle.MODEL_FILE).open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(bundle.BundleError, match="SHA-256"):
        bundle.load(directory)


def test_load_rejects_unknown_metadata(served: bundle.Bundle, tmp_path: Path) -> None:
    directory = _copy(served, tmp_path)
    path = directory / bundle.METADATA_FILE
    content = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**content, "extra": 1}), encoding="utf-8")
    with pytest.raises(bundle.BundleError, match="extra"):
        bundle.load(directory)
