"""Exercise actual Anomalib tensors on tiny synthetic inputs, without downloads."""

from pathlib import Path

import pytest

from inspectai_ml.model_config import ModelConfig

torch = pytest.importorskip("torch", reason="Install the optional M2 ML dependencies")
pytest.importorskip("anomalib", reason="Install the optional M2 ML dependencies")
FeatureModel = pytest.importorskip("inspectai_ml.feature_models").FeatureModel


def test_legacy_torchvision_checkpoint(tmp_path: Path) -> None:
    torchvision = pytest.importorskip("torchvision")
    backbone = torchvision.models.resnet18(weights=None).eval()
    legacy_state = {
        key: tensor
        for key, tensor in backbone.state_dict().items()
        if not key.endswith("num_batches_tracked")
    }
    path = tmp_path / "legacy-resnet18.pth"
    torch.save(legacy_state, path)
    model = FeatureModel(ModelConfig(image_size=64), "cpu")
    model.load_pretrained(path)
    extractor = torchvision.models.feature_extraction.create_feature_extractor(
        backbone, return_nodes=["layer2", "layer3"]
    )
    inputs = torch.rand(2, 3, 64, 64)
    torch.testing.assert_close(model.model.feature_extractor(inputs), extractor(inputs))


@pytest.mark.parametrize("algorithm", ["feature_distance", "patchcore"])
def test_actual_model_fit_and_tensor_checkpoint(algorithm: str, tmp_path: Path) -> None:
    torch.manual_seed(42)
    config = ModelConfig(algorithm=algorithm, image_size=64, coreset_ratio=0.125)
    model = FeatureModel(config, "cpu")
    images = torch.rand(2, 3, 64, 64)
    with pytest.raises(ValueError, match="not fitted"):
        model.predict_raw(images)
    model.add_training_batch(images)
    model.finish_fit()
    scores, maps = model.predict_raw(images)
    assert scores.shape == (2,) and maps.shape == (2, 1, 64, 64)
    assert torch.isfinite(scores).all() and (scores >= 0).all()
    assert torch.isfinite(maps).all() and (maps >= 0).all()
    path = tmp_path / "model.pt"
    torch.save(model.checkpoint(), path)
    loaded = FeatureModel(config, "cpu")
    loaded.restore(torch.load(path, map_location="cpu", weights_only=True))
    restored_scores, restored_maps = loaded.predict_raw(images)
    torch.testing.assert_close(scores, restored_scores)
    torch.testing.assert_close(maps, restored_maps)
    with pytest.raises(ValueError, match="additional training"):
        model.add_training_batch(images)


@pytest.mark.parametrize(
    "bad",
    [
        torch.empty(0, 3, 64, 64),
        torch.ones(1, 1, 64, 64),
        torch.full((1, 3, 64, 64), float("nan")),
        torch.full((1, 3, 64, 64), 2.0),
    ],
)
def test_input_contract(bad) -> None:
    model = FeatureModel(ModelConfig(image_size=64), "cpu")
    with pytest.raises(ValueError):
        model.add_training_batch(bad)
