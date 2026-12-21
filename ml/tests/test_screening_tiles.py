"""Exercise geometry, fallback behavior, artifact checks and frozen V4 features."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")

from inspectai_ml import screening, screening_frame  # noqa: E402
from inspectai_ml import screening_tiles as tiles  # noqa: E402


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_windows_cover_edges_and_stitch_constant_maps(scale: int) -> None:
    counts = np.zeros((267, 541), np.uint8)
    regions = tiles.windows(*counts.shape, scale)
    for region in regions:
        counts[region] += 1
    assert len(regions) == scale**2 and counts.min() == 1
    if scale > 1:
        assert counts.max() > 1
    maps = np.ones((len(regions), tiles.GRID, tiles.GRID), np.float32)
    assert np.allclose(tiles.stitch(maps, scale), 1)
    maps[:-1] = 0
    result = tiles.stitch(maps, scale)
    assert result[-1, -1] == pytest.approx(1)
    if scale > 1:
        assert result[0, 0] == 0


@pytest.mark.parametrize("color", [(0, 120, 50), (60, 80, 180), (30, 30, 30)])
def test_foreground_keeps_board_interior_and_margin(color: tuple) -> None:
    photo = np.full((300, 450, 3), 200, dtype=np.uint8)
    photo[50:240, 70:380] = color
    photo[140:170, 100:180] = 200
    mask = tiles.foreground(photo)
    assert mask is not None
    assert mask[150, 150] == mask[245, 160] == 1
    assert not mask[:30].any()
    assert not mask[:, -50:].any()


def test_foreground_abstains_on_ambiguous_and_cropped_objects() -> None:
    photo = np.zeros((300, 450, 3), np.uint8)
    assert tiles.foreground(photo) is None
    photo[50:250, 40:200] = 150
    photo[50:250, 260:420] = 240
    assert tiles.foreground(photo) is None
    photo[:200, 40:420] = 240
    assert tiles.foreground(photo) is None
    rng = np.random.default_rng(7)
    assert tiles.foreground(rng.integers(256, size=photo.shape, dtype=np.uint8)) is None


def test_all_variants_use_one_bounded_pass_and_restore_source_space() -> None:
    class TileFixture:
        device = "cpu"
        calls = 0

        def __call__(self, batch):
            self.calls += 1
            assert batch.shape == (21, tiles.DINO_SIDE, tiles.DINO_SIDE, 3)
            return torch.zeros(21, tiles.GRID, tiles.GRID)

    model = TileFixture()
    photo = np.full((257, 389, 3), 200, dtype=np.uint8)
    photo[50:200, 50:300] = 40
    results = tiles.score_tiles(
        model, photo, screening.resize_photo(photo), list(tiles.VARIANTS)
    )
    assert model.calls == 1
    for key, (score, evidence) in results.items():
        assert evidence.shape == photo.shape[:2]
        assert evidence[120, 120] == pytest.approx(score)
        assert bool(evidence[0, 0] == 0) == key.endswith("-masked")


def test_invalid_variant_weights_and_nonfinite_response(tmp_path: Path) -> None:
    weights = tmp_path / "untrusted.safetensors"
    weights.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="weights"):
        screening_frame.train_frame(tmp_path, weights, set(), "cpu", 1, dino=True)
    with pytest.raises(ValueError, match="tile scale"):
        tiles.windows(256, 256, 10)

    class Broken:
        device = "cpu"

        def __call__(self, batch):
            return torch.full((1, tiles.GRID, tiles.GRID), float("nan"))

    image = np.zeros((200, 200, 3), np.uint8)
    with pytest.raises(ValueError, match="output"):
        tiles.score_tiles(Broken(), image, image, ["frame"])


def test_frozen_dino_grid_and_box_targets() -> None:
    pytest.importorskip("timm")
    with pytest.raises(ValueError, match="variant"):
        screening.DinoDetector("cpu", "unknown")
    model = screening.DinoDetector("cpu", "frame").eval()
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.head.parameters())
    batch = torch.zeros(1, tiles.DINO_SIDE, tiles.DINO_SIDE, 3, dtype=torch.uint8)
    labels = screening_frame.box_grid([(1, 1, 0.001, 0.001)], tiles.GRID)
    assert labels.sum() == 1 and labels[-1, -1]
    assert model(batch).shape == (1, *labels.shape)
