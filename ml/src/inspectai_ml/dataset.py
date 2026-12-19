"""Validate the original Amazon VisA PCB layout without changing source data."""

import csv
import hashlib
import io
import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from importlib.resources import files
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

MAX_IMAGE_PIXELS = 25_000_000
CATEGORIES = ("pcb1", "pcb2", "pcb3", "pcb4")


class DatasetError(ValueError):
    """A dataset fails its integrity, split, or file-safety contract."""


@dataclass(frozen=True)
class Sample:
    """Validated sample with portable paths, original assignment and content IDs."""

    image: str
    mask: str | None
    label: str
    official_split: str
    split: str
    width: int
    height: int
    image_sha256: str
    pixel_sha256: str
    mask_sha256: str | None


def provenance(category: str = "pcb1") -> dict:
    """Return the pinned upstream split revision, attribution and release URL."""
    resource = files("inspectai_ml").joinpath("resources/provenance.json")
    if category not in CATEGORIES:
        raise DatasetError("Unsupported VisA category")
    return dict(json.loads(resource.read_text(encoding="utf-8")), category=category)


def official_records(category: str = "pcb1") -> list[dict[str, str]]:
    """Read one pinned PCB subset of Amazon's official one-class split."""
    source = provenance(category)
    content = (
        files("inspectai_ml").joinpath(f"resources/{category}_1cls.csv").read_bytes()
    )
    if hashlib.sha256(content).hexdigest() != source[f"{category}_split_sha256"]:
        raise DatasetError("Bundled official split checksum mismatch")
    return list(csv.DictReader(io.StringIO(content.decode("utf-8"))))


def safe_path(root: Path, relative: str, category: str = "pcb1") -> Path:
    """Resolve a category-scoped path, rejecting traversal and escaping symlinks."""
    parts = relative.split("/")
    if (
        not relative
        or "\\" in relative
        or ":" in relative
        or "\x00" in relative
        or any(part in {"", ".", ".."} for part in parts)
        or category not in CATEGORIES
        or parts[0] != category
        or PurePosixPath(relative).is_absolute()
    ):
        raise DatasetError(f"Unsafe PCB path: {relative!r}")
    resolved_root = root.resolve()
    path = resolved_root.joinpath(*parts).resolve()
    if not path.is_relative_to(resolved_root):
        raise DatasetError(f"Path escapes dataset root: {relative!r}")
    return path


def _read_image(path: Path, *, mask: bool = False) -> np.ndarray:
    try:
        with Image.open(path) as image:
            allowed = {"PNG"} if mask else {"JPEG", "PNG"}
            if image.format not in allowed or getattr(image, "n_frames", 1) != 1:
                raise DatasetError(f"Unsupported image content: {path}")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise DatasetError(f"Image exceeds {MAX_IMAGE_PIXELS} pixels: {path}")
            image.load()
            array = np.array(image if mask else image.convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise DatasetError(f"Cannot decode {path}: {error}") from error
    if mask and (array.ndim != 2 or not np.issubdtype(array.dtype, np.integer)):
        raise DatasetError(f"Mask must contain single-channel integer labels: {path}")
    return array


def validate_dataset(
    root: Path,
    records: Iterable[dict[str, str]] | None = None,
    *,
    category: str = "pcb1",
) -> tuple[Sample, ...]:
    """Decode referenced files and reject corrupt masks and train/test leakage.

    By default the pinned official split is mandatory. ``records`` supports small
    explicitly synthetic fixtures in tests; production CLI never overrides it.
    """
    root = root.resolve()
    records = official_records(category) if records is None else list(records)
    samples: list[Sample] = []
    paths: set[str] = set()
    content_splits: dict[str, str] = {}
    content_labels: dict[str, str] = {}
    for row in records:
        try:
            split, label = row["split"], row["label"]
            relative, mask_relative = row["image"], row["mask"]
        except KeyError as error:
            raise DatasetError(f"Missing CSV field: {error}") from error
        if row.get("object") != category or split not in {"train", "test"}:
            raise DatasetError("Unexpected VisA category or partition")
        if label not in {"normal", "anomaly"} or (
            split == "train" and label != "normal"
        ):
            raise DatasetError("Training must contain only normal images")
        folder = "Normal" if label == "normal" else "Anomaly"
        if not relative.startswith(f"{category}/Data/Images/{folder}/"):
            raise DatasetError(f"Image directory contradicts label: {relative}")
        if (label == "anomaly") != bool(mask_relative):
            raise DatasetError(f"Mask presence contradicts label: {relative}")
        if mask_relative and (
            not mask_relative.startswith(f"{category}/Data/Masks/Anomaly/")
            or PurePosixPath(mask_relative).stem != PurePosixPath(relative).stem
        ):
            raise DatasetError(f"Mask does not match image: {relative}")
        image_path = safe_path(root, relative, category)
        canonical = str(image_path).casefold()
        if canonical in paths:
            raise DatasetError(f"Duplicate image path: {relative}")
        paths.add(canonical)
        rgb = _read_image(image_path)
        height, width = rgb.shape[:2]
        content_id = hashlib.sha256(
            f"{width}x{height}:RGB:".encode() + rgb.tobytes()
        ).hexdigest()
        if content_id in content_splits and content_splits[content_id] != split:
            raise DatasetError(
                f"Decoded image content leaks across train/test: {relative}"
            )
        content_splits[content_id] = split
        if content_id in content_labels and content_labels[content_id] != label:
            raise DatasetError(f"Identical image has conflicting labels: {relative}")
        content_labels[content_id] = label
        mask_hash = None
        if mask_relative:
            mask_path = safe_path(root, mask_relative, category)
            mask_array = _read_image(mask_path, mask=True)
            if mask_array.shape != (height, width):
                raise DatasetError(f"Image/mask dimensions differ: {relative}")
            if not np.any(mask_array > 0):
                raise DatasetError(f"Anomalous image has empty mask: {relative}")
            mask_hash = hashlib.sha256(mask_path.read_bytes()).hexdigest()
        samples.append(
            Sample(
                image=relative,
                mask=mask_relative or None,
                label=label,
                official_split=split,
                split=split,
                width=width,
                height=height,
                image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                pixel_sha256=content_id,
                mask_sha256=mask_hash,
            )
        )
    counts = Counter((sample.official_split, sample.label) for sample in samples)
    required = {("train", "normal"), ("test", "normal"), ("test", "anomaly")}
    if set(counts) != required:
        raise DatasetError(
            "Dataset needs normal training and normal/anomalous test images"
        )
    return tuple(samples)


def split_validation(
    samples: tuple[Sample, ...], *, fraction: float = 0.2, seed: int = 42
) -> tuple[Sample, ...]:
    """Hold out normal training content groups using a stable seeded hash order.

    Test samples never participate. Identical decoded training images stay in
    the same partition, including if different file encodings were used.
    """
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise DatasetError(
            "Validation fraction must be finite and between zero and one"
        )
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise DatasetError("Seed must be an integer in [0, 2**32)")
    if any(s.split != s.official_split for s in samples):
        raise DatasetError("Validation must be assigned once from official samples")
    groups = {s.pixel_sha256 for s in samples if s.official_split == "train"}
    test_groups = {s.pixel_sha256 for s in samples if s.official_split == "test"}
    if groups & test_groups:
        raise DatasetError("Image content leaks across train/test")
    if len(groups) < 2:
        raise DatasetError("At least two distinct training images are needed")
    ordered = sorted(
        groups,
        key=lambda digest: hashlib.sha256(f"{seed}:{digest}".encode()).hexdigest(),
    )
    count = min(len(groups) - 1, max(1, math.ceil(len(groups) * fraction)))
    validation = set(ordered[:count])
    return tuple(
        replace(sample, split="validation")
        if sample.official_split == "train" and sample.pixel_sha256 in validation
        else sample
        for sample in sorted(samples, key=lambda sample: sample.image)
    )


def build_manifest(
    root: Path,
    *,
    fraction: float = 0.2,
    seed: int = 42,
    records: Iterable[dict[str, str]] | None = None,
    category: str = "pcb1",
) -> dict:
    """Validate the source release and describe immutable files and derived splits."""
    samples = split_validation(
        validate_dataset(root, records, category=category), fraction=fraction, seed=seed
    )
    source = (
        provenance(category)
        if records is None
        else {"dataset": "synthetic test fixture"}
    )
    serialized = [asdict(sample) for sample in samples]
    fingerprint = hashlib.sha256(
        json.dumps(serialized, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "schema_version": 1,
        "category": category,
        "source": source,
        "fingerprint_sha256": fingerprint,
        "preprocessing": {
            "height": 256,
            "width": 256,
            "color": "RGB",
            "layout": "CHW",
            "dtype": "float32",
            "range": [0, 1],
            "image_resize": "bilinear",
            "mask_resize": "nearest",
            "mask_binarization": "nonzero",
            "normalization": "divide-by-255",
            "augmentation": None,
        },
        "validation": {
            "fraction": fraction,
            "seed": seed,
            "method": "seeded-content-hash-v1",
        },
        "counts": dict(
            sorted(Counter(f"{s.split}/{s.label}" for s in samples).items())
        ),
        "samples": serialized,
    }
