"""Calibration order statistics, ties and insufficient normal-validation data."""

import pytest

from inspectai_ml.calibration import calibrate_threshold


def test_normal_validation_order_statistic() -> None:
    result = calibrate_threshold(list(range(181)))
    assert result["rank_one_based"] == 173
    assert result["threshold"] == 172
    assert result["validation_exceedances"] == 8
    assert result["comparison"] == ">"
    assert calibrate_threshold(list(reversed(range(181)))) == result


def test_ties_are_normal_at_threshold() -> None:
    result = calibrate_threshold([2.0] * 20)
    assert result["threshold"] == 2
    assert result["validation_exceedances"] == 0


@pytest.mark.parametrize(
    "scores,alpha",
    [
        ([], 0.05),
        ([1], 0.05),
        ([1, 2], 0.05),
        ([1, float("nan")], 0.5),
        ([1, float("inf")], 0.5),
        ([-1, 2], 0.5),
        ([1, 2], 0),
        ([1, 2], 1),
        ([1, 2], float("nan")),
    ],
)
def test_invalid_calibration(scores: list[float], alpha: float) -> None:
    with pytest.raises(ValueError):
        calibrate_threshold(scores, alpha=alpha)
