from pathlib import Path

import pandas as pd
import pytest

from mlops_template import bundle, domain, train
from mlops_template.data import Splits, split

# One valid record as JSON values, as a client sends it.
RECORD = domain.EXAMPLE.model_dump()


def records(rows: int, seed: int = 0) -> pd.DataFrame:
    """Invented labelled records: the inputs and the target, without a download.

    All tests outside ``test_domain.py`` get their data here. A project with real data replaces
    the call by a small generator of its own.
    """
    return domain.generate(rows, seed)


@pytest.fixture
def splits() -> Splits:
    return split(records(1500))


@pytest.fixture(scope="session")
def bundle_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One trained and exported bundle, shared by all tests that only read it."""
    root = tmp_path_factory.mktemp("served")
    tracking = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    parts = split(records(1500))
    # MLflow writes artifacts relative to the working directory.
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        train.run(parts, tracking, "0" * 64, log=lambda _: None)
        return train.export(tracking, parts, root / "bundle").resolve()


@pytest.fixture(scope="session")
def served(bundle_dir: Path) -> bundle.Bundle:
    return bundle.load(bundle_dir)
