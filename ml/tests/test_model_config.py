"""Validate model configuration and the identity of calibrated artifacts."""

from dataclasses import asdict

import pytest

from inspectai_ml.model_config import ModelConfig, model_identity


@pytest.mark.parametrize(
    "setting",
    [
        {"algorithm": "unknown"},
        {"image_size": 65},
        {"image_size": 0},
        {"batch_size": 0},
        {"cpu_threads": True},
        {"seed": -1},
        {"num_neighbors": 0},
        {"coreset_ratio": 0},
        {"coreset_ratio": float("nan")},
        {"alpha": 1},
        {"alpha": float("inf")},
    ],
)
def test_invalid_model_config(setting: dict) -> None:
    with pytest.raises(ValueError):
        ModelConfig(**setting)


def test_calibration_changes_model_identity() -> None:
    config = ModelConfig()
    metadata = {
        "checkpoint_sha256": "a" * 64,
        "config": asdict(config),
        "dataset_fingerprint": "b" * 64,
        "image_calibration": {"threshold": 2},
        "pixel_calibration": {"threshold": 3},
    }
    before = model_identity(metadata)
    assert len(before) == 16
    assert config.transform_metadata()["mean"] == [0.485, 0.456, 0.406]
    metadata["image_calibration"]["threshold"] = 4
    assert model_identity(metadata) != before
