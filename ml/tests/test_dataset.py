"""Validate actual bytes, annotation contracts and reproducible leak-free splits."""

import shutil
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inspectai_ml.dataset import (
    DatasetError,
    build_manifest,
    official_records,
    safe_path,
    split_validation,
    validate_dataset,
)


def test_pinned_official_split() -> None:
    records = official_records()
    assert Counter((row["split"], row["label"]) for row in records) == {
        ("train", "normal"): 904,
        ("test", "normal"): 100,
        ("test", "anomaly"): 100,
    }
    assert len({row["image"] for row in records}) == 1104


def test_split_preserves_test_and_is_order_independent(tiny_dataset) -> None:
    root, records = tiny_dataset
    validated = validate_dataset(root, records)
    split = split_validation(validated)
    reversed_split = split_validation(tuple(reversed(validated)))

    assert split == reversed_split
    assert Counter(sample.split for sample in split) == {
        "train": 8,
        "validation": 2,
        "test": 4,
    }
    original_test = {
        sample.image: asdict(sample) for sample in validated if sample.split == "test"
    }
    assert {
        sample.image: asdict(sample) for sample in split if sample.split == "test"
    } == original_test
    assert all(sample.label == "normal" for sample in split if sample.split != "test")
    groups = {
        part: {sample.pixel_sha256 for sample in split if sample.split == part}
        for part in ("train", "validation", "test")
    }
    assert not groups["train"] & groups["validation"]
    assert not (groups["train"] | groups["validation"]) & groups["test"]
    assert split_validation(validated, seed=43) != split


def test_duplicate_training_content_stays_together(tiny_dataset) -> None:
    root, records = tiny_dataset
    shutil.copyfile(root / records[0]["image"], root / records[1]["image"])
    samples = split_validation(validate_dataset(root, records))
    duplicates = [
        sample
        for sample in samples
        if sample.image in {records[0]["image"], records[1]["image"]}
    ]
    assert len({sample.split for sample in duplicates}) == 1


def test_content_leakage_detected_despite_different_encoding(tiny_dataset) -> None:
    root, records = tiny_dataset
    with Image.open(root / records[0]["image"]) as image:
        image.save(root / records[10]["image"], compress_level=0)
    with pytest.raises(DatasetError, match="leaks across train/test"):
        validate_dataset(root, records)


@pytest.mark.parametrize("fraction", [0, 1, -0.1, float("nan"), float("inf")])
def test_invalid_fraction(tiny_dataset, fraction: float) -> None:
    root, records = tiny_dataset
    with pytest.raises(DatasetError, match="fraction"):
        split_validation(validate_dataset(root, records), fraction=fraction)


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5])
def test_invalid_seed(tiny_dataset, seed: int) -> None:
    root, records = tiny_dataset
    with pytest.raises(DatasetError, match="Seed"):
        split_validation(validate_dataset(root, records), seed=seed)


@pytest.mark.parametrize(
    "mutation",
    [
        "corrupt",
        "missing",
        "wrong_mask_size",
        "empty_mask",
        "rgb_mask",
        "duplicate_path",
        "training_anomaly",
        "mask_missing",
        "other_category",
    ],
)
def test_invalid_dataset(tiny_dataset, mutation: str) -> None:
    root, original = tiny_dataset
    records = deepcopy(original)
    anomaly = records[-1]
    if mutation == "corrupt":
        (root / records[0]["image"]).write_bytes(b"not an image")
    elif mutation == "missing":
        records[0]["image"] = "pcb1/Data/Images/Normal/missing.png"
    elif mutation == "wrong_mask_size":
        Image.new("L", (2, 3), 1).save(root / anomaly["mask"])
    elif mutation == "empty_mask":
        Image.new("L", (16, 12), 0).save(root / anomaly["mask"])
    elif mutation == "rgb_mask":
        Image.new("RGB", (16, 12), "white").save(root / anomaly["mask"])
    elif mutation == "duplicate_path":
        records.append(records[0])
    elif mutation == "training_anomaly":
        anomaly["split"] = "train"
    elif mutation == "mask_missing":
        anomaly["mask"] = ""
    else:
        records[0]["object"] = "pcb2"
    with pytest.raises(DatasetError):
        validate_dataset(root, records)


@pytest.mark.parametrize(
    "relative",
    [
        "../pcb1/a",
        "/pcb1/a",
        "pcb1/../a",
        "pcb1\\a",
        "C:/pcb1/a",
        "pcb1/a:stream",
        "pcb2/a",
        "pcb1//a",
    ],
)
def test_unsafe_paths(tmp_path: Path, relative: str) -> None:
    with pytest.raises(DatasetError, match="Unsafe"):
        safe_path(tmp_path, relative)


def test_manifest_is_portable_and_sensitive_to_data_changes(tiny_dataset) -> None:
    root, records = tiny_dataset
    first = build_manifest(root, records=records)
    assert first == build_manifest(root, records=list(reversed(records)))
    assert str(root) not in str(first)
    assert first["source"]["dataset"] == "synthetic test fixture"
    image = root / records[0]["image"]
    with Image.open(image) as source:
        pixels = np.array(source)
    pixels[0, 0] = [1, 2, 3]
    Image.fromarray(pixels).save(image)
    second = build_manifest(root, records=records)
    assert first["fingerprint_sha256"] != second["fingerprint_sha256"]


def test_cannot_reassign_validation(tiny_dataset) -> None:
    root, records = tiny_dataset
    split = split_validation(validate_dataset(root, records))
    with pytest.raises(DatasetError, match="once"):
        split_validation(split)
