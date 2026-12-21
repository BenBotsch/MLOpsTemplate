import json
import subprocess
import sys
from pathlib import Path

import pytest

from mlops_template import domain
from mlops_template.cli import main
from tests.conftest import records


def test_the_whole_path_from_data_to_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(domain, "prepare", lambda path: records(1500).to_csv(path, index=False))

    with pytest.raises(SystemExit, match="run `mlops prepare` first"):
        main(["train"])
    for command in (["prepare"], ["train"], ["export"], ["report", "--no-figures"]):
        main(command)

    training = json.loads(Path("results/training.json").read_text(encoding="utf-8"))
    summary = json.loads(Path("results/report.json").read_text(encoding="utf-8"))
    tested = {i["metric"]: round(i["value"], 4) for i in summary["intervals"]}
    # The report scores the exported bundle and has to reproduce the test metrics of the training.
    assert {name: training["test"][name] for name in tested} == tested
    assert "report.md" in capsys.readouterr().out


def test_an_invalid_dataset_ends_with_the_reason(tmp_path: Path) -> None:
    (tmp_path / "dataset.csv").write_text("a\n1\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="lacks the columns"):
        main(["--data", str(tmp_path), "train"])


def test_serving_imports_neither_mlflow_nor_the_figures() -> None:
    code = (
        "import sys, mlops_template.api, mlops_template.cli; "
        "print([m for m in ('mlflow', 'matplotlib', 'httpx') if m in sys.modules])"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"
