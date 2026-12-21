"""Command line: ``mlops prepare | train | export | report | serve | drift | evaluate``."""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from mlops_template.bundle import Bundle

DATA = Path("data")
BUNDLE = Path("bundle")
TRACKING = "sqlite:///mlflow.db"
RESULTS = Path("results")
# 1 is a failed command and 2 a usage error. 3 means the check ran and found something, a drift
# alert or a weaker model, so a scheduled job can tell that apart.
EXIT_FINDING = 3


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlops", description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="dataset directory")
    parser.add_argument("--tracking-uri", default=TRACKING, help="MLflow tracking and registry")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="write the dataset of the domain")
    train_cmd = sub.add_parser("train", help="train the candidates, register and promote the best")
    train_cmd.add_argument("--seed", type=int, default=0)
    export_cmd = sub.add_parser("export", help="write the champion as a serving bundle")
    export_cmd.add_argument("--out", type=Path, default=BUNDLE)
    report_cmd = sub.add_parser("report", help="evaluate the bundle, write tables and figures")
    report_cmd.add_argument("--bundle", type=Path, default=BUNDLE)
    report_cmd.add_argument("--no-figures", action="store_true", help="only tables and JSON")
    serve_cmd = sub.add_parser("serve", help="serve a bundle over HTTP")
    serve_cmd.add_argument("--bundle", type=Path, default=BUNDLE)
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--port", type=int, default=8000)
    drift_cmd = sub.add_parser(
        "drift",
        help="PSI of a CSV of records against the training data",
        description=f"Exit status {EXIT_FINDING} if any input raises an alert.",
    )
    drift_cmd.add_argument("csv", type=Path)
    drift_cmd.add_argument("--bundle", type=Path, default=BUNDLE)
    evaluate_cmd = sub.add_parser(
        "evaluate",
        help="precision and recall on labelled records against the test metrics",
        description=f"Exit status {EXIT_FINDING} if precision or recall is below the test value.",
    )
    evaluate_cmd.add_argument("csv", type=Path, help="records with the target column (0 or 1)")
    evaluate_cmd.add_argument("--bundle", type=Path, default=BUNDLE)
    return parser


def _load_bundle(directory: Path) -> "Bundle":
    """Load a bundle; one of an older version ends the command with what to do."""
    from mlops_template import bundle

    try:
        return bundle.load(directory)
    except bundle.BundleError as error:
        raise SystemExit(str(error)) from error


def _load_dataset(root: Path) -> "pd.DataFrame":
    """Load the prepared dataset; a missing or invalid one ends the command with the reason."""
    from mlops_template.data import CSV_NAME, DatasetError, load

    path = root / CSV_NAME
    if not path.is_file():
        raise SystemExit(f"{path} is missing; run `mlops prepare` first")
    try:
        return load(path)
    except DatasetError as error:
        raise SystemExit(str(error)) from error


def _drift(csv: Path, directory: Path) -> None:
    """Print the PSI of a batch of records; exit with ``EXIT_FINDING`` on an alert."""
    from mlops_template import drift
    from mlops_template.data import DatasetError, load

    try:
        frame = load(csv, labelled=False)
    except DatasetError as error:
        raise SystemExit(str(error)) from error
    if len(frame) < drift.MIN_BATCH:
        raise SystemExit(f"drift needs at least {drift.MIN_BATCH} records, got {len(frame)}")
    items = drift.report(_load_bundle(directory).metadata.reference, frame)
    for item in items:
        print(f"{item.feature:<22} PSI {item.psi:.4f}  {item.level}")
    if any(item.level == "alert" for item in items):
        raise SystemExit(EXIT_FINDING)


def _evaluate(csv: Path, directory: Path) -> None:
    """Print how the bundle does on labelled records; exit with ``EXIT_FINDING`` if worse."""
    from mlops_template import outcomes
    from mlops_template.data import DatasetError, load

    try:
        frame = load(csv)
    except DatasetError as error:
        raise SystemExit(str(error)) from error
    served = _load_bundle(directory)
    comparison = outcomes.compare(served, frame)
    print(
        f"{len(frame)} records, model version {served.metadata.version}, "
        f"threshold {served.metadata.threshold:.3f}"
    )
    print(outcomes.table(comparison))
    if any(metric.below for metric in comparison.metrics):
        raise SystemExit(EXIT_FINDING)


def main(argv: list[str] | None = None) -> None:
    """Run one command."""
    args = _parser().parse_args(argv)

    # Imports per command, so serving needs neither MLflow nor the training code.
    if args.command == "prepare":
        from mlops_template.data import prepare

        print(prepare(args.data))
    elif args.command in {"train", "export"}:
        from mlops_template import train
        from mlops_template.data import CSV_NAME, DatasetError, sha256, split

        if args.command == "train":
            try:
                # The split stays fixed, so validation scores of different seeds compare.
                splits = split(_load_dataset(args.data))
            except DatasetError as error:
                raise SystemExit(str(error)) from error
            digest = sha256(args.data / CSV_NAME)
            outcome = train.run(splits, args.tracking_uri, digest, seed=args.seed)
            RESULTS.mkdir(exist_ok=True)
            result = {
                "validation": {c.name: c.val.to_dict() for c in outcome.candidates},
                "registered": {
                    "candidate": outcome.best.name,
                    "version": outcome.version,
                },
                "test": outcome.test.to_dict(),
            }
            text = json.dumps(result, indent=2) + "\n"
            (RESULTS / "training.json").write_text(text, encoding="utf-8", newline="\n")
            print(f"test of {outcome.best.name}: {outcome.test.to_dict()}")
        else:
            print(train.export(args.tracking_uri, args.out))
    elif args.command == "report":
        from mlops_template import report

        served = _load_bundle(args.bundle)
        frame = _load_dataset(args.data)
        evaluation = report.evaluate(frame, served)
        evaluation.latency = report.latency(served, frame)
        pictures = ""
        if not args.no_figures:
            from mlops_template import figures

            written = figures.render(evaluation, RESULTS / "figures")
            print(f"{len(written)} figures in {RESULTS / 'figures'}")
            pictures = figures.markup(evaluation)
        for path in report.write(evaluation, RESULTS, pictures):
            print(path)
    elif args.command == "serve":
        import uvicorn

        from mlops_template.api import create_app

        # The API logs one JSON line per request; uvicorn's own access log would repeat it.
        level = os.environ.get("MLOPS_LOG_LEVEL", "INFO").upper()
        logging.basicConfig(level=level, format="%(message)s")
        # The key comes from the environment, never from an argument that shows up in `ps`.
        app = create_app(_load_bundle(args.bundle), api_key=os.environ.get("MLOPS_API_KEY") or None)
        uvicorn.run(app, host=args.host, port=args.port, access_log=False)
    elif args.command == "drift":
        _drift(args.csv, args.bundle)
    elif args.command == "evaluate":
        _evaluate(args.csv, args.bundle)
