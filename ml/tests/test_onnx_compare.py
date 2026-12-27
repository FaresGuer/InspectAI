"""Check static ONNX export and strict comparison without external weights."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
compare = pytest.importorskip("inspectai_ml.onnx_compare")


def test_export_two_layers(tmp_path: Path) -> None:
    class Extractor(torch.nn.Module):
        def forward(self, rgb):
            return {"layer2": rgb + 1, "layer3": rgb[:, :, ::2, ::2] * 2}

    graph = tmp_path / "test.onnx"
    compare.export_features(Extractor(), 8, graph)
    features = compare.OrtFeatures(graph, 1)
    inputs = torch.arange(192, dtype=torch.float32).reshape(1, 3, 8, 8)
    torch.testing.assert_close(features(inputs), Extractor()(inputs))
    with pytest.raises(ValueError, match="feature layers"):
        compare.export_features(torch.nn.Identity(), 8, tmp_path / "bad.onnx")


def test_agreement_rejects_changed_verdict_or_mask_and_large_drift() -> None:
    reference = compare.Prediction(
        "id", 0.5, 1.0, 1.0, "normal", np.zeros((2, 2)), np.zeros((2, 2), bool), 1.0
    )
    checks = compare.Agreement()
    assert not checks.passed
    checks.update(reference, replace(reference, anomaly_score=0.500001))
    assert checks.passed
    for change in (
        {"classification": "anomalous"},
        {"mask": ~reference.mask},
        {"anomaly_score": 0.51},
        {"anomaly_map": reference.anomaly_map + 0.01},
    ):
        checks = compare.Agreement()
        checks.update(reference, replace(reference, **change))
        assert not checks.passed
    for change in (
        {"pixel_threshold": 1.1},
        {"image_threshold": 0.8},
        {"model_id": "other"},
        {"mask": np.zeros((1, 2), bool)},
        {"anomaly_map": np.full((2, 2), np.nan)},
        {"anomaly_score": np.inf},
    ):
        with pytest.raises(ValueError, match="Incompatible"):
            checks.update(reference, replace(reference, **change))
