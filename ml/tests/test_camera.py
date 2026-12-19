"""Exposure, camera training boundaries and compatibility with pcb1-v1."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inspectai_ml.model_config import ModelConfig

cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
camera = pytest.importorskip("inspectai_ml.augmentation")
board = pytest.importorskip("inspectai_ml.board")
inputs = pytest.importorskip("inspectai_ml.model_input")


def test_global_lighting_compensation_preserves_spatial_detail() -> None:
    rng = np.random.default_rng(3)
    face = rng.integers(0, 110, (256, 256, 3), dtype=np.uint8)
    brighter = face * 2 + np.uint8([12, 8, 24])
    expected = board.normalize_lighting(face)
    np.testing.assert_array_equal(board.normalize_lighting(brighter), expected)
    brighter[180:] = 0
    np.testing.assert_array_equal(
        board.normalize_lighting(brighter)[:180], expected[:180]
    )
    assert expected.std() > 40
    flat = board.normalize_lighting(np.zeros_like(face))
    assert (flat == 145).all()


def test_camera_reproducibility_and_input_integrity() -> None:
    rgb = np.random.default_rng(2).integers(0, 256, (300, 400, 3), dtype=np.uint8)
    copy = rgb.copy()
    view = camera.camera_view(rgb, seed=42, digest="a" * 64)
    assert view.dtype == np.uint8 and view.shape[1] < rgb.shape[1]
    np.testing.assert_array_equal(rgb, copy)
    np.testing.assert_array_equal(
        view, camera.camera_view(rgb, seed=42, digest="a" * 64)
    )
    assert not np.array_equal(view, camera.camera_view(rgb, seed=42, digest="b" * 64))
    assert not np.array_equal(view, camera.camera_view(rgb, seed=10, digest="a" * 64))


@pytest.mark.parametrize(
    "split,label",
    [
        ("validation", "normal"),
        ("test", "normal"),
        ("test", "anomaly"),
        ("train", "anomaly"),
    ],
)
def test_only_training_normals_can_be_augmented(tmp_path, split, label) -> None:
    samples = [{"split": split, "label": label}]
    with pytest.raises(ValueError, match="training normals"):
        camera.camera_batch(tmp_path, samples, ModelConfig(preprocessing="pcb1-v2"))


def test_camera_batch_uses_normalized_pipeline(tmp_path: Path) -> None:
    rgb = np.full((600, 800, 3), 64, np.uint8)
    rgb[160:401, 130:671] = (10, 115, 195)
    for x in (245, 555):
        cv2.circle(rgb, (x, 280), 90, (200, 200, 200), -1)
    rgb[170:222, 346:454] = 215
    path = tmp_path / "pcb1" / "board.png"
    path.parent.mkdir()
    Image.fromarray(rgb).save(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    sample = dict(
        split="train", label="normal", image="pcb1/board.png", image_sha256=digest
    )
    config = ModelConfig(preprocessing="pcb1-v2")
    batch = camera.camera_batch(tmp_path, [sample], config)
    simulated = camera.camera_view(rgb, seed=config.seed, digest=digest)
    prepared = inputs.prepare_board(simulated, config)
    np.testing.assert_array_equal(batch[0].numpy(), prepared.pixels)
    assert batch.shape == (1, 3, 256, 256)
    assert torch.isfinite(batch).all() and 0 <= batch.min() <= batch.max() <= 1
    assert (batch[0, :, board.board_region() == 0] == 127 / 255).all()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    legacy = ModelConfig(preprocessing="pcb1-v1")
    assert "lighting" not in legacy.transform_metadata()
    assert "lighting" in config.transform_metadata()
    with pytest.raises(ValueError, match="training normals"):
        camera.camera_batch(tmp_path, [sample], legacy)
    with pytest.raises(ValueError, match="requires PatchCore"):
        ModelConfig(algorithm="feature_distance", preprocessing="pcb1-v2")
