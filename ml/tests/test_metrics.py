"""Check threshold ties, pooled rankings and the PRO region weighting."""

import numpy as np
import pytest

pytest.importorskip("scipy", reason="Install the optional ML dependencies")
pytest.importorskip("sklearn", reason="Install the optional ML dependencies")
metrics_module = pytest.importorskip("inspectai_ml.metrics")
PixelMetrics = metrics_module.PixelMetrics
image_metrics = metrics_module.image_metrics


def test_image_metrics_use_the_saved_threshold_and_strict_comparison():
    result = image_metrics([False, False, True, True], [0.1, 0.8, 0.5, 0.9], 0.5)
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (1, 1, 1, 1)
    assert result["auroc"] == 0.75
    assert result["f1"] == result["precision"] == result["recall"] == 0.5


@pytest.mark.parametrize(
    ("scores", "expected_auc", "expected_pro"),
    [([1, 0], 1.0, 1.0), ([0, 1], 0.0, 0.0), ([1, 1], 0.5, 0.15)],
)
def test_pixel_curve_perfect_inverted_and_tied(scores, expected_auc, expected_pro):
    metrics = PixelMetrics(scale=1)
    metrics.update(np.array([scores]), np.array([[True, False]]))
    result = metrics.result()
    assert result["auroc"] == pytest.approx(expected_auc)
    assert result["aupro_at_30_fpr"] == pytest.approx(expected_pro)


def test_pro_weights_disconnected_regions_equally():
    metrics = PixelMetrics(scale=1)
    metrics.update(
        np.array([[2.0, 1.0, 0.0, 0.0]]),
        np.array([[True, False, True, True]]),
    )
    result = metrics.result()
    assert result["defect_regions"] == 2
    assert result["auroc"] == pytest.approx(1 / 3)
    assert result["aupro_at_30_fpr"] == pytest.approx(0.5)
