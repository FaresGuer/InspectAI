"""Normal-only finite-sample threshold calibration, independent of test data."""

import math
from collections.abc import Sequence

import numpy as np


def calibrate_threshold(scores: Sequence[float], *, alpha: float = 0.05) -> dict:
    """Choose an upper order statistic using only normal calibration scores.

    An anomaly is a score strictly greater than the threshold. The rank is
    ceil((n + 1) * (1 - alpha)); insufficient data for a finite threshold is an
    error. A false-alarm bound requires exchangeable calibration/future normal
    samples. Neither scores nor thresholds are calibrated probabilities.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("At least two normal validation scores are required")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Calibration scores must be finite and nonnegative")
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("Alpha must be finite and between zero and one")
    rank = math.ceil((values.size + 1) * (1 - alpha))
    if rank > values.size:
        raise ValueError("Insufficient normal validation data for the requested alpha")
    threshold = float(np.sort(values)[rank - 1])
    return {
        "threshold": threshold,
        "normal_validation_count": int(values.size),
        "alpha": alpha,
        "rank_one_based": rank,
        "comparison": ">",
        "method": "normal-validation-upper-order-statistic-v1",
        "validation_exceedances": int(np.count_nonzero(values > threshold)),
        "assumption": "exchangeable calibration and future normal images",
    }
