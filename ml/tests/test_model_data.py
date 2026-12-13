"""Reject modified official splits even if an attacker recomputes the fingerprint."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from inspectai_ml.dataset import (
    DatasetError,
    Sample,
    official_records,
    provenance,
    split_validation,
)
from inspectai_ml.model_data import checked_image, partition, read_manifest


def write_manifest(path: Path, manifest: dict) -> None:
    manifest["fingerprint_sha256"] = hashlib.sha256(
        json.dumps(manifest["samples"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def protocol_manifest(tmp_path: Path) -> tuple[Path, dict]:
    # Synthetic metadata only: no generated image is represented as a real experiment.
    samples = []
    for row in official_records():
        digest = hashlib.sha256(row["image"].encode()).hexdigest()
        samples.append(
            Sample(
                image=row["image"],
                mask=row["mask"] or None,
                label=row["label"],
                official_split=row["split"],
                split=row["split"],
                width=16,
                height=12,
                image_sha256=digest,
                pixel_sha256=digest,
                mask_sha256=digest if row["mask"] else None,
            )
        )
    derived = split_validation(tuple(samples))
    manifest = {
        "schema_version": 1,
        "category": "pcb1",
        "source": provenance(),
        "validation": {"fraction": 0.2, "seed": 42, "method": "seeded-content-hash-v1"},
        "counts": {
            "train/normal": 723,
            "validation/normal": 181,
            "test/normal": 100,
            "test/anomaly": 100,
        },
        "samples": [asdict(sample) for sample in derived],
    }
    path = tmp_path / "synthetic-metadata.json"
    write_manifest(path, manifest)
    return path, manifest


def test_official_protocol_validation(protocol_manifest) -> None:
    path, manifest = protocol_manifest
    assert read_manifest(path) == manifest
    assert len(partition(manifest, "train")) == 723
    assert len(partition(manifest, "validation")) == 181
    assert len(partition(manifest, "test")) == 200


@pytest.mark.parametrize(
    "mutation",
    [
        "test_to_validation",
        "train_label",
        "omission",
        "duplicate",
        "source",
        "checksum",
        "fraction",
        "dimensions",
        "counts",
    ],
)
def test_modified_manifest_is_rejected(protocol_manifest, mutation: str) -> None:
    path, manifest = protocol_manifest
    samples = manifest["samples"]
    if mutation == "test_to_validation":
        next(sample for sample in samples if sample["official_split"] == "test")[
            "split"
        ] = "validation"
    elif mutation == "train_label":
        next(sample for sample in samples if sample["official_split"] == "train")[
            "label"
        ] = "anomaly"
    elif mutation == "omission":
        samples.pop()
    elif mutation == "duplicate":
        samples[-1] = samples[0]
    elif mutation == "source":
        manifest["source"]["commit"] = "unknown"
    elif mutation == "checksum":
        samples[0]["image_sha256"] = "bad"
    elif mutation == "fraction":
        manifest["validation"]["fraction"] = 0.3
    elif mutation == "dimensions":
        samples[0]["width"] = -1
    else:
        manifest["counts"]["train/normal"] = 1
    write_manifest(path, manifest)
    with pytest.raises(DatasetError):
        read_manifest(path)


def test_changed_source_bytes_are_rejected(tiny_dataset) -> None:
    root, rows = tiny_dataset
    row = rows[0]
    sample = {
        "image": row["image"],
        "image_sha256": hashlib.sha256((root / row["image"]).read_bytes()).hexdigest(),
    }
    assert checked_image(root, sample).is_file()
    (root / row["image"]).write_bytes(b"changed")
    with pytest.raises(DatasetError, match="changed since M1"):
        checked_image(root, sample)
