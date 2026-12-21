"""The domain: everything that is specific to one prediction problem.

This is the only module to replace for a new project, see ``docs/adapting.md``. The rest of the
package reads the names below and knows nothing about customers. It must not import other modules
of the package except ``schema``.

The example predicts whether a customer cancels a subscription. Its data is generated, so the
template runs without a download, and its scores say nothing about real customers.
"""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field

from mlops_template.schema import BaseRecord

# Name of the registered model and of the MLflow experiment.
NAME = "customer-churn"
# Title of the HTTP API.
TITLE = "Customer churn"
# Label column of the dataset: 1 is the positive class that the model looks for.
TARGET = "churned"


class Record(BaseRecord):
    """One customer. The bounds reject impossible values, not unusual ones.

    A ``float`` becomes a numeric input and a ``Literal`` of strings a categorical one.
    """

    contract: Literal["monthly", "yearly", "two_year"] = Field(description="Contract period.")
    tenure_months: float = Field(ge=0, lt=1_200)
    monthly_fee: float = Field(ge=0, lt=10_000)
    usage_hours: float = Field(ge=0, le=744, description="Hours of use in the last month.")
    support_calls: float = Field(ge=0, lt=1_000, description="Calls in the last three months.")
    late_payments: float = Field(ge=0, le=12, description="Late payments in the last year.")


# A valid, ordinary record. ``/ready`` scores it to check that the model can predict.
EXAMPLE = Record(
    contract="monthly",
    tenure_months=12,
    monthly_fee=45,
    usage_hours=20,
    support_calls=1,
    late_payments=0,
)

# Columns that ``add_features`` adds. Candidates are trained with and without them.
ENGINEERED = ("fee_per_hour", "calls_per_month")

# The categorical input by which the report breaks down recall, or None.
SEGMENT: str | None = "contract"

# The report shows what this shift of one numeric input does to the drift check.
DRIFT_INPUT = "monthly_fee"
DRIFT_OFFSET = 15.0


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the price of an hour of use and the support calls per month of the contract."""
    out = frame.copy()
    out["fee_per_hour"] = out["monthly_fee"] / (out["usage_hours"] + 1)
    out["calls_per_month"] = out["support_calls"] / (out["tenure_months"] + 1)
    return out


def generate(rows: int, seed: int = 0) -> pd.DataFrame:
    """Invented customers; the chance to cancel follows a fixed rule plus random noise."""
    rng = np.random.default_rng(seed)
    contract = rng.choice(["monthly", "yearly", "two_year"], rows, p=[0.55, 0.3, 0.15])
    frame = pd.DataFrame(
        {
            "contract": contract,
            "tenure_months": np.minimum(rng.exponential(26, rows), 120).round(),
            "monthly_fee": np.clip(rng.normal(45, 12, rows), 10, None).round(2),
            "usage_hours": np.minimum(rng.gamma(2.0, 11.0, rows), 744).round(1),
            "support_calls": rng.poisson(1.2, rows).astype(float),
            "late_payments": np.minimum(rng.poisson(0.5, rows), 12).astype(float),
        }
    )
    price = np.minimum(frame["monthly_fee"] / (frame["usage_hours"] + 1), 15)
    score = (
        -6.4
        + 1.6 * (frame["contract"] == "monthly")
        - 1.2 * (frame["contract"] == "two_year")
        + 0.55 * price
        + 0.7 * frame["support_calls"]
        + 1.1 * frame["late_payments"]
        - 0.03 * frame["tenure_months"]
    )
    frame[TARGET] = (rng.random(rows) < 1 / (1 + np.exp(-score))).astype(int)
    return frame


def prepare(path: Path) -> None:
    """Write the dataset as a CSV with the fields of ``Record`` and the target.

    A real project downloads or exports its data here. Pin a download with its SHA-256.
    """
    generate(6_000).to_csv(path, index=False, lineterminator="\n")
