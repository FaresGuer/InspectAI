"""Actual small tensor artifacts exercise loading, output geometry and integrity."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inspectai_ml.model_config import ModelConfig, model_identity

torch = pytest.importorskip("torch", reason="Install the optional M2 ML dependencies")
pytest.importorskip("anomalib", reason="Install the optional M2 ML dependencies")
module = pytest.importorskip("inspectai_ml.inference")
FeatureModel = pytest.importorskip("inspectai_ml.feature_models").FeatureModel


@pytest.fixture
def tensor_artifact(tmp_path: Path) -> tuple[Path, Path]:
    # Random synthetic tensors test plumbing, not pretrained model performance.
    config = ModelConfig(algorithm="feature_distance", image_size=64)
    model = FeatureModel(config, "cpu")
    model.add_training_batch(torch.rand(2, 3, 64, 64))
    model.finish_fit()
    folder = tmp_path / "synthetic-artifact"
    folder.mkdir()
    torch.save(model.checkpoint(), folder / "model.pt")
    metadata = {
        "schema_version": 1,
        "status": "calibrated",
        "algorithm": config.algorithm,
        "config": asdict(config),
        "transforms": config.transform_metadata(),
        "checkpoint_sha256": hashlib.sha256(
            (folder / "model.pt").read_bytes()
        ).hexdigest(),
        "dataset_fingerprint": "synthetic test fixture",
        "image_calibration": {"threshold": 1.0, "comparison": ">"},
        "pixel_calibration": {"threshold": 0.0, "comparison": ">"},
    }
    metadata["model_id"] = model_identity(metadata)
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    image = tmp_path / "input.png"
    Image.new("RGB", (32, 24), (10, 100, 200)).save(image)
    return folder, image


def test_inference_and_exports(tensor_artifact, tmp_path: Path) -> None:
    folder, image = tensor_artifact
    before = image.read_bytes()
    engine = module.InferenceEngine(folder, "cpu")
    prediction = engine.predict(image)
    assert prediction.anomaly_map.shape == (24, 32)
    assert prediction.mask.shape == (24, 32)
    assert prediction.anomaly_map.dtype == np.float32
    assert prediction.mask.dtype == np.bool_
    assert prediction.latency_ms >= 0
    assert prediction.classification == (
        "anomalous" if prediction.anomaly_score > 1 else "normal"
    )
    output = tmp_path / "prediction"
    summary = module.save_prediction(prediction, image, output)
    saved_map = np.load(output / "anomaly_map.npy", allow_pickle=False)
    np.testing.assert_array_equal(saved_map, prediction.anomaly_map)
    with Image.open(output / "mask.png") as mask:
        np.testing.assert_array_equal(np.asarray(mask) > 0, saved_map > 0)
    for name in ("heatmap.png", "overlay.png"):
        with Image.open(output / name) as exported:
            assert exported.size == (32, 24)
    assert json.loads((output / "prediction.json").read_text()) == summary
    assert image.read_bytes() == before
    with pytest.raises(ValueError, match="exists"):
        module.save_prediction(prediction, image, output)


@pytest.mark.parametrize(
    "mutation", ["checkpoint", "threshold", "transforms", "incomplete"]
)
def test_artifact_tampering_is_rejected(tensor_artifact, mutation: str) -> None:
    folder, _ = tensor_artifact
    metadata_path = folder / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if mutation == "checkpoint":
        (folder / "model.pt").write_bytes(b"corrupt")
    elif mutation == "threshold":
        metadata["image_calibration"]["threshold"] = 999
    elif mutation == "transforms":
        metadata["transforms"]["mean"] = [0, 0, 0]
    else:
        metadata["status"] = "fitting"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError):
        module.InferenceEngine(folder, "cpu")
