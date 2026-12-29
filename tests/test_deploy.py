"""Keeps the deployment files in step with the code they describe."""

import re
import tomllib
from pathlib import Path

from mlops_template.drift import ALERT

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "deploy" / "helm" / "mlops"


def test_chart_app_version_is_the_package_version() -> None:
    """The chart deploys the image that the package version names."""
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    chart = (CHART / "Chart.yaml").read_text()

    assert re.search(rf'^appVersion: "{re.escape(version)}"$', chart, re.MULTILINE)


def test_drift_alert_level_is_the_one_of_the_drift_check() -> None:
    """Prometheus alerts at the PSI where `mlops drift` reports an alert."""
    values = (CHART / "values.yaml").read_text()

    match = re.search(r"^  driftPsi: ([0-9.]+)$", values, re.MULTILINE)

    assert match is not None
    assert float(match.group(1)) == ALERT


def test_prometheus_image_is_pinned_to_a_version() -> None:
    """A floating tag would change the monitoring between two installs."""
    values = (CHART / "values.yaml").read_text()

    assert re.search(r"^  image: prom/prometheus:v\d+\.\d+\.\d+$", values, re.MULTILINE)


def test_chart_runs_as_the_user_of_the_image() -> None:
    """Kubernetes cannot verify the named user of the image, so the chart sets the uid."""
    dockerfile = (ROOT / "Dockerfile").read_text()
    uid = re.search(r"--uid (\d+)", dockerfile)
    api = (CHART / "templates" / "api.yaml").read_text()

    assert uid is not None
    assert f"runAsUser: {uid.group(1)}" in api


def test_error_ratio_alert_leaves_out_probes_and_scrapes() -> None:
    """Their steady 200s would hide a failing /predict at low traffic."""
    api = (CHART / "templates" / "api.yaml").read_text()
    rules = (CHART / "templates" / "prometheus.yaml").read_text()
    operational = {*re.findall(r"^ +path: (/\S+)$", api, re.MULTILINE), "/metrics"}
    alert = rules.split("- alert: MlopsErrorRatio")[1].split("- alert:")[0]

    selectors = re.findall(r"mlops_requests_total(\{[^}]*\})?", alert)

    assert operational == {"/health", "/ready", "/metrics"}
    assert len(selectors) == 2
    assert ['status=~"5.."' in selector for selector in selectors] == [True, False]
    for selector in selectors:
        excluded = re.search(r'route!~"([^"]+)"', selector)
        assert excluded is not None
        assert set(excluded.group(1).split("|")) == operational
