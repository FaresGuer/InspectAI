"""Check training-only references, orientation, unique matches and abstention."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from inspectai_ml.dataset import DatasetError, official_records, safe_path
from inspectai_ml.model_config import BoardNotFound, ModelConfig

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("anomalib")

from inspectai_ml import routing  # noqa: E402
from inspectai_ml.layout import Keypoints, Reference  # noqa: E402


@pytest.mark.parametrize(
    ("category", "total", "tests"),
    [("pcb2", 1101, 200), ("pcb3", 1106, 201), ("pcb4", 1105, 201)],
)
def test_official_views(tmp_path: Path, category: str, total: int, tests: int) -> None:
    records = official_records(category)
    assert len(records) == total
    assert sum(row["split"] == "test" for row in records) == tests
    assert all(row["image"].startswith(f"{category}/") for row in records)
    with pytest.raises(DatasetError):
        safe_path(tmp_path, records[0]["image"], "pcb1")
    with pytest.raises(DatasetError):
        official_records("../pcb1")


def texture(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (500, 660, 3), dtype=np.uint8)


@pytest.mark.parametrize("profile", ["pcb2-v1", "pcb3-v1", "pcb4-v1"])
def test_reference_roundtrip(profile: str) -> None:
    rgb = texture(42)
    state = Reference.fit(profile, rgb).state()
    restored = Reference.restore(profile, state)
    aligned, registration = restored.align(np.rot90(rgb))
    assert registration.shape == (660, 500)
    assert aligned.shape == (256, 256, 3)
    assert np.all(aligned[registration.region == 0] == 127)
    with pytest.raises(BoardNotFound):
        restored.align(texture(83))
    with pytest.raises(ValueError, match="Invalid board reference"):
        Reference.restore(
            profile, dict(state, descriptors=state["descriptors"][:, :16])
        )


@pytest.mark.parametrize("shape", [(90, 90), (100, 5000), (512, 512)])
def test_unusable_images(shape: tuple[int, int]) -> None:
    with pytest.raises(BoardNotFound):
        Keypoints.detect(np.zeros((*shape, 3), np.uint8))


def test_requires_one_unique_match(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rgb = texture(1)

    def engine(path: Path, device: str):
        profile = f"{path.name}-v1"
        reference = Reference.fit(profile, rgb if path.name == "pcb2" else texture(2))
        return SimpleNamespace(
            model=SimpleNamespace(
                config=ModelConfig(preprocessing=profile), reference=reference
            )
        )

    primary = SimpleNamespace(
        model=SimpleNamespace(config=ModelConfig(preprocessing="pcb1-v2"))
    )
    monkeypatch.setattr(routing, "InferenceEngine", engine)
    router = routing.BoardRouter(primary, tmp_path, "cpu")
    assert router.identify(rgb)[0] == "pcb2"
    with pytest.raises(BoardNotFound, match="unique"):
        router.identify(texture(3))
    # Both pcb3 and pcb4 references see the same image.
    with pytest.raises(BoardNotFound, match="unique"):
        router.identify(texture(2))
    primary.model.config = ModelConfig()
    with pytest.raises(ValueError, match="aligned"):
        routing.BoardRouter(primary, tmp_path, "cpu")
