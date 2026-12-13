"""Validate M1 manifests and enforce training/calibration/test boundaries."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from inspectai_ml.dataset import (
    DatasetError,
    Sample,
    official_records,
    provenance,
    safe_path,
    split_validation,
)


def read_manifest(path: Path) -> dict:
    """Verify provenance, the sample fingerprint and every official assignment."""
    if path.stat().st_size > 4 * 1024**2:
        raise DatasetError("Manifest exceeds the 4 MiB size limit")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise DatasetError("Manifest must be a JSON object")
    if manifest.get("schema_version") != 1 or manifest.get("category") != "pcb1":
        raise DatasetError("Unsupported manifest schema or category")
    source = provenance()
    recorded_source = manifest.get("source")
    if not isinstance(recorded_source, dict) or any(
        recorded_source.get(key) != source[key]
        for key in (
            "commit",
            "pcb1_split_sha256",
            "release",
            "category",
        )
    ):
        raise DatasetError("Manifest does not use the pinned official pcb1 release")
    serialized = manifest.get("samples", [])
    if not isinstance(serialized, list) or len(serialized) != len(official_records()):
        raise DatasetError(
            "Manifest must contain every official pcb1 sample exactly once"
        )
    fingerprint = hashlib.sha256(
        json.dumps(serialized, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if fingerprint != manifest.get("fingerprint_sha256"):
        raise DatasetError("Manifest sample fingerprint mismatch")
    expected = {row["image"]: row for row in official_records()}
    seen: set[str] = set()
    original = []
    for entry in serialized:
        try:
            sample = Sample(**entry)
        except TypeError as error:
            raise DatasetError("Invalid manifest sample fields") from error
        if not isinstance(sample.image, str):
            raise DatasetError("Image path must be a string")
        row = expected.get(sample.image)
        if row is None or sample.image in seen:
            raise DatasetError("Unexpected or duplicate manifest image")
        seen.add(sample.image)
        if (
            sample.label != row["label"]
            or sample.official_split != row["split"]
            or sample.mask != (row["mask"] or None)
        ):
            raise DatasetError(
                "Manifest changed an official label, mask or test assignment"
            )
        if sample.split not in {"train", "validation", "test"}:
            raise DatasetError("Invalid derived partition")
        if any(
            not isinstance(entry[key], str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry[key])
            for key in (
                "image_sha256",
                "pixel_sha256",
            )
        ):
            raise DatasetError("Invalid image checksum")
        if (
            any(
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
                for value in (sample.width, sample.height)
            )
            or sample.width * sample.height > 25_000_000
        ):
            raise DatasetError("Invalid source image dimensions")
        original.append(Sample(**dict(entry, split=sample.official_split)))
    if seen != set(expected):
        raise DatasetError("Manifest omits official pcb1 samples")
    validation = manifest.get("validation")
    if (
        not isinstance(validation, dict)
        or validation.get("method") != "seeded-content-hash-v1"
    ):
        raise DatasetError("Unsupported validation protocol")
    if not isinstance(validation.get("fraction"), (int, float)):
        raise DatasetError("Invalid validation fraction")
    recreated = split_validation(
        tuple(original), fraction=validation["fraction"], seed=validation["seed"]
    )
    if {sample.image: sample.split for sample in recreated} != {
        sample["image"]: sample["split"] for sample in serialized
    }:
        raise DatasetError("Manifest partition differs from the documented M1 protocol")
    counts = dict(
        Counter(f"{sample['split']}/{sample['label']}" for sample in serialized)
    )
    if counts != manifest.get("counts"):
        raise DatasetError("Manifest counts differ from its samples")
    return manifest


def partition(manifest: dict, split: str) -> list[dict]:
    """Select only the explicitly requested partition, preserving stable ordering."""
    if split not in {"train", "validation", "test"}:
        raise DatasetError("Unknown dataset partition")
    selected = sorted(
        (sample for sample in manifest["samples"] if sample["split"] == split),
        key=lambda sample: sample["image"],
    )
    if not selected:
        raise DatasetError(f"Empty {split} partition")
    if split != "test" and any(sample["label"] != "normal" for sample in selected):
        raise DatasetError("Fitting and calibration accept only normal images")
    return selected


def checked_image(root: Path, sample: dict) -> Path:
    """Check current file bytes against M1 before using a training/inference image."""
    path = safe_path(root, sample["image"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != sample["image_sha256"]:
        raise DatasetError(f"Source image changed since M1: {sample['image']}")
    return path
