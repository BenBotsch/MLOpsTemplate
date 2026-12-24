# Adapting the template

## 1. Replace the domain

[`domain.py`](../src/mlops_template/domain.py) is the only module that knows the prediction problem.
The rest of the package reads these names:

| Name | Meaning |
| --- | --- |
| `NAME` | Name of the registered model and the MLflow experiment |
| `TITLE` | Title of the HTTP API |
| `TARGET` | Label column with 0 and 1; 1 is the class to find |
| `Record` | The inputs. `float` is a numeric input, a `Literal` of strings a categorical one |
| `EXAMPLE` | One valid record; `/ready` scores it |
| `ENGINEERED` | Columns that `add_features` adds |
| `add_features` | Returns a copy of the frame with these columns; must give finite numbers |
| `SEGMENT` | A categorical input by which the report splits recall, or `None` |
| `DRIFT_INPUT`, `DRIFT_OFFSET` | A numeric input and a shift large enough for an alert (PSI from 0.25) |
| `prepare(path)` | Writes the dataset as a CSV with the fields of `Record` and `TARGET` |

`generate` belongs to the example. Only `prepare` and the tests use it.

Bounds in `Record` should reject impossible values, not unusual ones: the API answers an invalid
record with 422, and training stops at it. The shift by `DRIFT_OFFSET` is not checked against the
bounds in the report, but the drift step of CI is.

## 2. Bring real data

`prepare` may download, query or export; the caller writes to a temporary file and renames it, so an
interrupted run leaves nothing behind. Pin a download with its SHA-256 and stop if it differs. See
[`data.py` of PredictiveMaintenanceMLOps](https://github.com/BenBotsch/PredictiveMaintenanceMLOps/blob/main/src/pmm/data.py)
for an example. `data/` is not tracked by git.

Check whether the random split in `data.py` fits. Rows of the same person or machine belong in the
same split, and data with a time order is tested on the latest part.

## 3. Adjust the tests

- Replace `tests/test_domain.py`.
- `records(rows, seed)` in `tests/conftest.py` must return invented, valid and labelled records.
  With real data, write a small generator there. The label has to depend on the inputs, because
  some tests expect a model that beats guessing.
- The data needs positives in every split, and a shift of `DRIFT_INPUT` by two standard deviations
  must raise an alert. A numeric input with a few distinct values is a poor choice.
- With that, all other tests pass unchanged; those on segments are skipped if `SEGMENT` is `None`. `tests/test_schema.py` checks that the names in `domain.py`
  fit together.

## 4. Rename the package

Replace `mlops_template` and `mlops-template` in `src/`, `tests/`, `pyproject.toml` and the workflow,
rename the directory and run `uv lock`. The command `mlops`, the metric prefix `mlops_` and the
variables `MLOPS_*` can stay, and so can the names in `deploy/`; `tests/test_deploy.py` imports the
package, so it is renamed with the other tests. Change the badge URLs in the README.

## 5. Publish the results

Run `prepare`, `train`, `export` and `report`, commit `results/` and fill in the
[model card](model_card.md). For a fresh start, delete `mlflow.db`, `mlruns/`, `data/` and `bundle/`
of the example and everything in `results/`
first.
