import json
import logging
import shutil
from pathlib import Path

import mlflow.artifacts
import mlflow.models
import pytest
import sklearn
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient

from mlops_template import bundle, drift, train
from mlops_template.api import create_app
from mlops_template.cli import main
from mlops_template.data import NUMERIC, Splits, split
from mlops_template.domain import TARGET
from mlops_template.model import CANDIDATES
from tests.conftest import RECORD, records

SHA = "0" * 64


@pytest.fixture
def tracking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    # MLflow writes artifacts relative to the working directory.
    monkeypatch.chdir(tmp_path)
    return f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"


def test_training_registers_the_best_candidate_and_promotes_it(
    splits: Splits, tracking: str
) -> None:
    outcome = train.run(splits, tracking, SHA, log=lambda _: None)

    assert len(outcome.candidates) == len(CANDIDATES)
    assert outcome.best.val.pr_auc == max(c.val.pr_auc for c in outcome.candidates)
    assert (outcome.version, outcome.promoted) == ("1", True)


def test_a_worse_retraining_keeps_the_champion(splits: Splits, tracking: str) -> None:
    train.run(splits, tracking, SHA, log=lambda _: None)
    noisy = Splits(
        splits.train.sample(frac=1.0, random_state=1).assign(
            **{TARGET: splits.train[TARGET].sample(frac=1.0, random_state=2).to_numpy()}
        ),
        splits.val,
        splits.test,
    )

    outcome = train.run(noisy, tracking, SHA, log=lambda _: None)

    assert (outcome.version, outcome.promoted) == ("2", False)
    assert train.export(tracking, Path("bundle")).joinpath("metadata.json").is_file()
    assert bundle.load(Path("bundle")).metadata.version == "1"


def test_an_export_describes_the_training_of_the_champion(
    splits: Splits, tracking: str, tmp_path: Path
) -> None:
    outcome = train.run(splits, tracking, SHA, log=lambda _: None)

    metadata = bundle.load(train.export(tracking, tmp_path / "bundle")).metadata

    counts = metadata.test_counts
    flagged = counts["true_positive"] + counts["false_positive"]
    assert sum(counts.values()) == len(splits.test)
    assert counts["true_positive"] / flagged == pytest.approx(outcome.test.precision, abs=1e-4)
    assert metadata.reference == bundle.reference_of(splits.train)


def test_the_champion_is_compared_on_the_new_validation_split(
    splits: Splits, tracking: str
) -> None:
    train.run(splits, tracking, SHA, log=lambda _: None)
    client = MlflowClient()
    # The score on the old data must not decide: with it, no new model could ever win.
    client.set_model_version_tag(train.MODEL_NAME, "1", "val_pr_auc", "1.0")

    outcome = train.run(splits, tracking, "1" * 64, log=lambda _: None)

    assert (outcome.version, outcome.promoted) == ("2", True)
    run = client.get_run(outcome.best.run_id)
    assert run.data.params["data_sha256"] == "1" * 64


def test_a_logged_model_pins_its_requirements(splits: Splits, tracking: str) -> None:
    outcome = train.run(splits, tracking, SHA, log=lambda _: None)

    model = mlflow.artifacts.download_artifacts(f"models:/{train.MODEL_NAME}/{outcome.version}")
    pinned = Path(model, "requirements.txt").read_text(encoding="utf-8").split()
    assert f"scikit-learn=={sklearn.__version__}" in pinned
    assert {line.split("==")[0] for line in pinned} >= set(train.REQUIREMENTS)


def test_bundle_keeps_threshold_and_test_metrics(served: bundle.Bundle) -> None:
    assert 0 < served.metadata.threshold < 1
    assert {"pr_auc", "recall", "precision"} <= set(served.metadata.test_metrics)


def test_bundle_keeps_the_counts_behind_the_test_metrics(served: bundle.Bundle) -> None:
    counts, metrics = served.metadata.test_counts, served.metadata.test_metrics
    hits = counts["true_positive"]

    assert sum(counts.values()) == len(split(records(1500)).test)
    assert hits / (hits + counts["false_positive"]) == pytest.approx(metrics["precision"], abs=1e-4)
    assert hits / (hits + counts["false_negative"]) == pytest.approx(metrics["recall"], abs=1e-4)


def test_export_records_the_scikit_learn_that_fitted_the_model(
    splits: Splits, tracking: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    train.run(splits, tracking, SHA, log=lambda _: None)
    info = mlflow.models.get_model_info(f"models:/{train.MODEL_NAME}@{train.ALIAS}")
    info.flavors["sklearn"]["sklearn_version"] = "1.0.0"
    monkeypatch.setattr(mlflow.models, "get_model_info", lambda _: info)

    train.export(tracking, Path("bundle"))

    recorded = json.loads(Path("bundle/metadata.json").read_text(encoding="utf-8"))["libraries"]
    assert recorded == bundle.installed_libraries() | {"scikit-learn": "1.0.0"}


def changed_bundle(source: Path, target: Path, change: dict[str, object]) -> Path:
    """A copy of a bundle with other metadata; None removes a field."""
    shutil.copytree(source, target)
    path = target / bundle.METADATA_FILE
    content = json.loads(path.read_text(encoding="utf-8")) | change
    path.write_text(json.dumps({k: v for k, v in content.items() if v is not None}), "utf-8")
    return target


def test_loading_with_the_recorded_libraries_is_quiet(
    bundle_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    loaded = bundle.load(bundle_dir)

    assert loaded.metadata.libraries["scikit-learn"] == sklearn.__version__
    assert not [r for r in caplog.records if r.name == "mlops_template.bundle"]


def test_loading_with_other_libraries_says_which(
    tmp_path: Path, bundle_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    recorded = bundle.installed_libraries() | {"scikit-learn": "1.0.0"}
    other = changed_bundle(bundle_dir, tmp_path / "bundle", {"libraries": recorded})

    bundle.load(other)

    (record,) = [r for r in caplog.records if r.name == "mlops_template.bundle"]
    assert record.levelno == logging.WARNING
    assert json.loads(record.getMessage()) == {
        "event": "library_mismatch",
        "differences": {"scikit-learn": {"bundle": "1.0.0", "installed": sklearn.__version__}},
    }


def test_a_bundle_of_an_older_version_says_what_to_do(tmp_path: Path, bundle_dir: Path) -> None:
    old = changed_bundle(bundle_dir, tmp_path / "bundle", {"test_counts": None, "libraries": None})

    with pytest.raises(bundle.BundleError, match=r"test_counts, libraries: .* `mlops export`"):
        bundle.load(old)
    with pytest.raises(SystemExit, match="`mlops export` again"):
        main(["serve", "--bundle", str(old)])


def extremes(served: bundle.Bundle) -> list[dict[str, object]]:
    """The record of the test split that the model finds least suspicious, and the most."""
    frame = split(records(1500)).test.drop(columns=[TARGET])
    probability = served.model.predict_proba(frame)[:, 1]
    rows = frame.iloc[[int(probability.argmin()), int(probability.argmax())]]
    return [{str(k): v for k, v in row.items()} for row in rows.to_dict("records")]


def test_predict_flags_the_suspicious_record_only(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))

    response = client.post("/predict", json={"records": extremes(served)})

    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "1"
    assert [p["positive"] for p in body["predictions"]] == [False, True]
    for item in body["predictions"]:
        assert item["positive"] == (item["probability"] >= body["threshold"])


@pytest.mark.parametrize(
    "change",
    [{NUMERIC[0]: "fast"}, {NUMERIC[0]: None}, {"extra": 1}],
)
def test_predict_rejects_invalid_records(served: bundle.Bundle, change: dict[str, object]) -> None:
    response = TestClient(create_app(served)).post("/predict", json={"records": [RECORD | change]})

    assert response.status_code == 422


@pytest.mark.parametrize("count", [0, 1001])
def test_predict_rejects_empty_and_oversized_batches(served: bundle.Bundle, count: int) -> None:
    response = TestClient(create_app(served)).post("/predict", json={"records": [RECORD] * count})

    assert response.status_code == 422


def test_drift_needs_a_batch_and_reports_a_shift(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))
    shifted = records(drift.MIN_BATCH, seed=5)
    shifted[NUMERIC[0]] += 3 * shifted[NUMERIC[0]].std()

    too_small = client.post("/drift", json={"records": [RECORD] * (drift.MIN_BATCH - 1)})
    response = client.post(
        "/drift", json={"records": shifted.drop(columns=[TARGET]).to_dict("records")}
    )

    assert too_small.status_code == 422
    assert response.json()["alert"] is True
    assert response.json()["features"][0]["feature"] == NUMERIC[0]


def test_health_and_metadata(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))

    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/metadata").json()["name"] == train.MODEL_NAME


def test_api_key_protects_everything_except_the_probes(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served, api_key="s3cret"))
    body = {"records": [RECORD]}

    assert client.post("/predict", json=body).status_code == 401
    assert client.post("/predict", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/metadata").status_code == 401
    assert client.get("/metrics").status_code == 401
    assert client.post("/drift", json=body).status_code == 401
    assert client.get("/metrics", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.post("/predict", json=body, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200


def test_without_an_api_key_the_api_is_open(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))

    assert client.post("/predict", json={"records": [RECORD]}).status_code == 200


def test_ready_reports_a_model_that_cannot_predict(served: bundle.Bundle) -> None:
    class Broken:
        def predict_proba(self, _: object) -> None:
            raise RuntimeError("broken")

    broken = bundle.Bundle(Broken(), served.metadata)

    assert TestClient(create_app(broken)).get("/ready").status_code == 503


def test_oversized_bodies_get_413(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served, max_body_bytes=500))

    declared = client.post("/predict", json={"records": [RECORD] * 10})
    chunked = client.post("/predict", content=iter([b'{"records": [', b" " * 600, b"]}"]))
    small = client.post("/predict", json={"records": [RECORD]})

    assert (declared.status_code, chunked.status_code, small.status_code) == (413, 413, 200)


def test_metrics_count_requests_and_predictions(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))
    client.post("/predict", json={"records": extremes(served)})
    client.post("/predict", json={"records": []})

    text = client.get("/metrics").text

    assert 'mlops_requests_total{method="POST",route="/predict",status="200"} 1.0' in text
    assert 'mlops_requests_total{method="POST",route="/predict",status="422"} 1.0' in text
    assert "mlops_records_scored_total 2.0" in text
    assert "mlops_positives_predicted_total 1.0" in text
    assert f'mlops_model_info{{name="{train.MODEL_NAME}"' in text


def test_metrics_of_two_apps_are_separate(served: bundle.Bundle) -> None:
    first, second = TestClient(create_app(served)), TestClient(create_app(served))
    first.post("/predict", json={"records": [RECORD]})

    assert "mlops_records_scored_total 0.0" in second.get("/metrics").text


def test_unknown_paths_share_one_metric_label(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))
    client.get("/nothing-here")
    client.get("/also-nothing")

    text = client.get("/metrics").text

    assert 'route="unmatched",status="404"} 2.0' in text
    assert "nothing-here" not in text


def test_drift_sets_the_psi_gauge(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))
    batch = records(drift.MIN_BATCH, seed=3).drop(columns=[TARGET]).to_dict("records")
    client.post("/drift", json={"records": batch})

    assert f'mlops_drift_psi{{feature="{NUMERIC[0]}"}}' in client.get("/metrics").text


@pytest.mark.parametrize(
    ("sent", "echoed"),
    [("abc-123", True), ("", False), ("x" * 65, False), ("bad id;rm", False)],
)
def test_request_id_is_echoed_only_when_plain(
    served: bundle.Bundle, sent: str, echoed: bool
) -> None:
    response = TestClient(create_app(served)).get("/health", headers={"X-Request-ID": sent})

    returned = response.headers["X-Request-ID"]
    assert (returned == sent) is echoed
    assert returned


def test_each_request_is_logged_as_json_without_records(
    served: bundle.Bundle, caplog: pytest.LogCaptureFixture
) -> None:
    client = TestClient(create_app(served))

    with caplog.at_level(logging.INFO, logger="mlops_template.api"):
        client.post("/predict", json={"records": [RECORD]}, headers={"X-Request-ID": "r1"})

    entry = json.loads(caplog.records[-1].getMessage())
    assert entry | {"duration_ms": 0} == {
        "event": "request",
        "request_id": "r1",
        "method": "POST",
        "route": "/predict",
        "status": 200,
        "duration_ms": 0,
    }
    assert not [name for name in RECORD if name in caplog.text]


def test_a_crashing_request_is_counted_and_logged_as_500(
    served: bundle.Bundle, caplog: pytest.LogCaptureFixture
) -> None:
    class Broken:
        def predict_proba(self, _: object) -> None:
            raise RuntimeError("broken")

    app = create_app(bundle.Bundle(Broken(), served.metadata))
    client = TestClient(app, raise_server_exceptions=False)

    with caplog.at_level(logging.INFO, logger="mlops_template.api"):
        response = client.post("/predict", json={"records": [RECORD]})

    entry = json.loads(caplog.records[-1].getMessage())
    assert response.status_code == 500
    assert (entry["route"], entry["status"]) == ("/predict", 500)
    text = client.get("/metrics").text
    assert 'mlops_requests_total{method="POST",route="/predict",status="500"} 1.0' in text


def test_the_largest_drift_batch_fits_the_body_limit(served: bundle.Bundle) -> None:
    batch = records(10_000, seed=3).drop(columns=[TARGET]).to_dict("records")

    response = TestClient(create_app(served)).post("/drift", json={"records": batch})

    assert response.status_code == 200
