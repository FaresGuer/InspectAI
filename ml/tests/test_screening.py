"""Check that experimental localization never needs a target-board template."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from inspectai_ml.dataset import CATEGORIES

pytest.importorskip("torch")
pytest.importorskip("cv2")
from inspectai_ml import screening, screening_experiment, screening_fit, solder  # noqa: E402


def test_synthetic_targets_are_seeded_and_leave_sources_unchanged() -> None:
    image = np.random.default_rng(42).integers(256, size=(256, 300, 3), dtype=np.uint8)
    original = image.copy()
    rng1, rng2 = np.random.default_rng(42), np.random.default_rng(42)
    counts = []
    for _ in range(20):
        sample, mask = screening_fit.training_pair(image, rng1)
        repeated, target = screening_fit.training_pair(image, rng2)
        assert np.array_equal(sample, repeated)
        assert np.array_equal(mask, target)
        assert mask.shape == sample.shape[:2] == (160, 160)
        assert np.isin(mask, [0, 1]).all()
        counts.append(mask.sum())
    assert 0 in counts and max(counts) > 0
    assert np.array_equal(image, original)


@pytest.mark.parametrize("shape", [(100, 250), (512, 512), (128, 900)])
def test_unusable_photo(shape: tuple[int, int]) -> None:
    with pytest.raises(screening.UnusablePhoto):
        screening.resize_photo(np.zeros((*shape, 3), dtype=np.uint8))


def test_split_guards() -> None:
    groups = screening_experiment.HOLDOUTS
    assert groups["ultrasonic"] == ("pcb1", "pcb2")
    assert sorted(k for held in groups.values() for k in held) == list(CATEGORIES)
    row = {"pixel_sha256": "same", "split": "train"}
    manifests = {k: {"category": k, "samples": [row]} for k in CATEGORIES}
    with pytest.raises(ValueError, match="Duplicate"):
        screening_experiment.check_splits(manifests)
    with pytest.raises(ValueError, match="Duplicate"):
        screening_experiment.check_splits(
            {"pcb1": {"category": "pcb1", "samples": [row, dict(row, split="test")]}}
        )
    with pytest.raises(ValueError, match="Invalid design"):
        screening_experiment.verify_fold(
            {"config": {"sources": list(CATEGORIES)}},
            {k: {"fingerprint_sha256": k} for k in CATEGORIES},
            groups["optical"],
        )


@pytest.mark.parametrize("mixed", [False, True])
def test_local_fit_round_trip_and_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mixed: bool
) -> None:
    monkeypatch.setattr(screening_fit, "EPOCHS", 1)
    rng = np.random.default_rng(7)
    photos = {
        str(i): rng.integers(256, size=(180, 180, 3), dtype=np.uint8) for i in range(16)
    }
    validation = {}
    for i in range(20):
        path = tmp_path / f"{i}.png"
        Image.fromarray(rng.integers(256, size=(165, 400, 3), dtype=np.uint8)).save(
            path
        )
        validation[path.name] = path
    model = tmp_path / "model"
    boxes = solder.parse_boxes("3 0.5 0.5 0.2 0.3")
    extra = [solder.annotated_crop(photos["0"], boxes, 160, rng)] if mixed else None
    screening_fit.fit(photos, validation, {"pcb3": "fixture"}, model, "cpu", extra)
    engine = screening.ScreeningEngine(model, "cpu")
    assert engine.model.profile == (screening.MIXED if mixed else screening.PROFILE)
    result = engine.predict(validation["0.png"])
    assert result.anomaly_map.shape == (165, 400)
    assert np.array_equal(result.mask, result.anomaly_map > result.pixel_threshold)
    assert result.anomaly_score > 0
    assert engine.metadata["image_calibration"]["normal_validation_count"] == 20
    meta = model / "metadata.json"
    changed = json.loads(meta.read_text(encoding="utf-8"))
    changed["image_calibration"]["threshold"] += 1
    meta.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid screening"):
        screening.ScreeningEngine(model, "cpu")


@pytest.mark.parametrize(
    "bad",
    [
        "9 0.5 0.5 1 1",
        "1 nan 0.4 0.1 0.1",
        "2 0 0 -0.1 1",
        "0 0 0 0 0",
        "3 1.1 0.3 0.5 1",
        "2 0 0 1",
    ],
)
def test_invalid_solder_annotation(bad: str) -> None:
    with pytest.raises(ValueError):
        solder.parse_boxes(bad)


def test_solder_boxes_and_camera_geometry() -> None:
    photo = np.zeros((160, 160, 3), dtype=np.uint8)
    photo[60:100, 20:60] = 240
    boxes = solder.parse_boxes("8 0.25 0.5 0.25 0.25\n")
    rng = np.random.default_rng(17)
    pair = solder.annotated_crop(photo, boxes, 160, rng)
    assert np.array_equal(pair[1], photo[:, :, 0] > 0)
    for _ in range(10):
        image, mask = screening_fit.vary_camera(pair, rng)
        assert image[mask > 0].mean() > image[mask == 0].mean() + 130
    assert not solder.annotated_crop(photo, solder.parse_boxes(""), 160, rng)[1].any()


def test_solder_archive_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "fixture.zip"
    with ZipFile(path, "w") as out:
        out.writestr(
            "final_solder/split_manifest.csv",
            "file,split,group\na.jpg,train,1\nb.jpg,test,1\n",
        )
    with pytest.raises(ValueError, match="Incorrect supplemental"):
        list(solder.samples(path, "train"))
    with ZipFile(path) as archive, pytest.raises(ValueError, match="crosses"):
        solder.split_members(archive, "train")
    rng = np.random.default_rng(42)
    photo = rng.integers(256, size=(160, 160, 3), dtype=np.uint8)

    def fixture(archive, split):
        assert split == "train"
        yield "a.jpg", photo, []

    monkeypatch.setattr(solder, "samples", fixture)
    digest = hashlib.sha256(b"160x160:RGB:" + photo.tobytes()).hexdigest()
    with pytest.raises(ValueError, match="overlaps"):
        solder.training_crops(path, {digest}, 160, 42)


def test_solder_split_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "split.zip"
    with ZipFile(path, "w") as out:
        out.writestr(
            "final_solder/split_manifest.csv",
            "file,split,group\na.jpg,train,1\nb.jpg,test,2\n",
        )
        out.writestr("final_solder/images/train/a.jpg", b"train")
        out.writestr("final_solder/images/test/b.jpg", b"test")
    monkeypatch.setitem(solder.SPLIT_COUNTS, "train", 1)
    with ZipFile(path) as archive:
        assert solder.split_members(archive, "train") == [
            "final_solder/images/train/a.jpg"
        ]
        with pytest.raises(ValueError, match="Unsupported"):
            solder.split_members(archive, "arbitrary")


def test_whole_frame_targets_and_frozen_features() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from inspectai_ml.screening_frame import GRID, box_grid

    target = box_grid([(0.0, 0.0, 0.001, 0.001), (1.0, 1.0, 0.001, 0.001)])
    assert target.sum() == 2 and target[0, 0] and target[-1, -1]
    assert not box_grid([]).any()
    model = screening.FrameDetector("cpu").eval()
    assert all(not p.requires_grad for p in model.fine.parameters())
    assert all(not p.requires_grad for p in model.coarse.parameters())
    assert all(p.requires_grad for p in model.head.parameters())
    batch = torch.zeros(
        1, screening.FRAME_SIDE, screening.FRAME_SIDE, 3, dtype=torch.uint8
    )
    assert model(batch).shape == (1, GRID, GRID)


def test_external_fold_rejects_holdout_training_paths() -> None:
    sources = ["pcb3", "pcb4"]
    manifests = {name: {"fingerprint_sha256": name} for name in CATEGORIES}
    fingerprints = {name: name for name in sources}
    metadata = {
        "config": {
            "profile": screening.FRAME,
            "sources": sources,
            "solder_sha256": solder.ARCHIVE_HASH,
        },
        "source_fingerprints": fingerprints,
        "dataset_fingerprint": hashlib.sha256(
            json.dumps(fingerprints, sort_keys=True).encode()
        ).hexdigest(),
        "training_images": [
            f"final_solder/images/train/{i}.jpg"
            for i in range(solder.SPLIT_COUNTS["train"])
        ],
    }
    metadata["training_images"][0] = "final_solder/images/test/other.jpg"
    with pytest.raises(ValueError, match="Invalid design"):
        screening_experiment.verify_fold(metadata, manifests, ("pcb1", "pcb2"))
