"""Geometry, rejection and masked PatchCore checks on synthetic fixtures."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inspectai_ml.model_config import BoardNotFound, ModelConfig

cv2 = pytest.importorskip("cv2")
board = pytest.importorskip("inspectai_ml.board")


def module_photo(background: tuple[int, int, int] = (65, 65, 65)) -> np.ndarray:
    """Draw a simple blue module with two transducers, oscillator and header."""
    rgb = np.full((500, 600, 3), background, np.uint8)
    rgb[120:301, 100:501] = (0, 115, 185)
    for x in (185, 415):
        cv2.circle(rgb, (x, 210), 67, (190, 190, 190), -1)
    rgb[130:164, 258:342] = 220
    for x in (267, 289, 311, 333):
        rgb[301:360, x - 3 : x + 3] = 235
    return rgb


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_registration_and_source_projection(turns: int) -> None:
    rgb = np.rot90(module_photo(), turns)
    aligned, registration = board.align_board(rgb)
    assert aligned.shape == (256, 256, 3)
    assert (aligned[20, 128] == 220).all()
    assert (aligned[board.board_region() == 0] == 127).all()
    assert aligned[210, 96:160].max() == 235
    scores = np.zeros((256, 256), np.float32)
    scores[12:30, 120:136] = 1
    restored, region = registration.restore(scores)
    assert restored.shape == rgb.shape[:2]
    assert np.rot90(restored, -turns)[140, 300] == 1
    assert np.rot90(region, -turns)[350, 300]
    assert not region[0, 0]
    assert not restored[~region].any()


def test_perspective_and_scale() -> None:
    matrix = cv2.getPerspectiveTransform(
        np.float32([[100, 120], [500, 120], [500, 300], [100, 300]]),
        np.float32([[162, 101], [480, 151], [454, 300], [134, 234]]),
    )
    image = cv2.warpPerspective(module_photo(), matrix, (600, 500))
    aligned, _ = board.align_board(image)
    assert (aligned[20, 128] == 220).all()
    assert aligned[210, 96:160].max() > 200


def test_reject_unregistered_photos() -> None:
    blue_box = module_photo()
    blue_box[120:301, 100:501] = (0, 115, 185)
    for image in [
        blue_box,
        module_photo()[:310],
        module_photo()[:, 120:],
        np.zeros((32, 32, 3), np.uint8),
        np.zeros_like(blue_box),
        np.hstack([module_photo(), module_photo()]),
    ]:
        with pytest.raises(BoardNotFound):
            board.align_board(image)


def test_profile_contract() -> None:
    for kwargs in [{"algorithm": "feature_distance"}, {"image_size": 128}]:
        with pytest.raises(ValueError, match="requires PatchCore"):
            ModelConfig(preprocessing="pcb1-v1", **kwargs)
    with pytest.raises(ValueError, match="Unsupported preprocessing"):
        ModelConfig(preprocessing="unknown")
    assert ModelConfig().preprocessing == "full"


def test_masked_patchcore_and_exports(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("anomalib")
    from inspectai_ml.feature_models import FeatureModel
    from inspectai_ml.inference import InferenceEngine, save_prediction
    from inspectai_ml.model_input import prepare_input

    config = ModelConfig(preprocessing="pcb1-v1", coreset_ratio=0.01)
    path = tmp_path / "sample.png"
    rgb = module_photo()
    Image.fromarray(rgb).save(path)
    inputs = prepare_input(path, config)
    alternate = rgb.copy()
    alternate[:, :90] = (255, 50, 40)
    alternate[380:] = 255
    aligned, _ = board.align_board(alternate)
    np.testing.assert_allclose(inputs.pixels, aligned.transpose(2, 0, 1) / 255)
    model = FeatureModel(config, "cpu")
    images = torch.from_numpy(inputs.pixels).unsqueeze(0).repeat(2, 1, 1, 1)
    model.add_training_batch(images)
    count = int(board.board_region()[::8, ::8].sum())
    assert 0 < count < 1024
    assert model.model.embedding_store[0].shape[0] == 2 * count
    model.finish_fit()
    engine = InferenceEngine.__new__(InferenceEngine)
    engine.model = model
    engine.metadata = {
        "model_id": "fixture",
        "transforms": config.transform_metadata(),
        "image_calibration": {"threshold": 1},
        "pixel_calibration": {"threshold": 0},
    }
    prediction = engine.predict(path)
    assert np.isfinite(prediction.anomaly_score)
    assert prediction.mask.any()
    assert not prediction.anomaly_map[~prediction.region].any()
    output = tmp_path / "prediction"
    save_prediction(prediction, path, output)
    for name in ["overlay", "heatmap"]:
        with Image.open(output / f"{name}.png") as exported:
            outside = ~prediction.region
            np.testing.assert_array_equal(np.asarray(exported)[outside], rgb[outside])
