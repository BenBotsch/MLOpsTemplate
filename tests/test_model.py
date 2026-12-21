import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from mlops_template.data import Splits
from mlops_template.domain import TARGET
from mlops_template.model import CANDIDATES, Kind, best_threshold, build, score


@pytest.mark.parametrize(("kind", "engineered"), CANDIDATES)
def test_every_candidate_beats_guessing(kind: Kind, engineered: bool, splits: Splits) -> None:
    model = build(kind, engineered=engineered).fit(
        splits.train.drop(columns=[TARGET]), splits.train[TARGET]
    )

    probability = model.predict_proba(splits.val.drop(columns=[TARGET]))[:, 1]

    guessing = splits.val[TARGET].mean()
    assert average_precision_score(splits.val[TARGET], probability) > 1.5 * guessing


def test_threshold_maximises_f1() -> None:
    truth = np.array([0, 0, 0, 1, 1])
    probability = np.array([0.1, 0.2, 0.6, 0.7, 0.9])

    threshold = best_threshold(truth, probability)

    assert threshold == pytest.approx(0.7)
    assert score(truth, probability, threshold).f1 == pytest.approx(1.0)


def test_score_without_positive_predictions_is_zero() -> None:
    result = score(np.array([0, 1]), np.array([0.1, 0.2]), threshold=0.9)

    assert (result.precision, result.recall, result.f1) == (0, 0, 0)
