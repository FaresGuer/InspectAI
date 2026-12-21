"""Read the pinned supplemental assembly dataset in memory, without extraction."""

import csv
import hashlib
import io
import math
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

REVISION = "219ff5062b63bd7de745a1669a3d336243695440"
ARCHIVE_HASH = "b9e96640784bcc9670771cc0a4d228ab839b1c5f5b422d4728c657994303d4e7"
ARCHIVE_SIZE = 401009068
SPLIT_COUNTS = {"train": 3836, "val": 687, "test": 686}
Box = tuple[float, float, float, float]


def parse_boxes(text: str) -> list[Box]:
    """Validate YOLO annotations and merge the nine categories into one target."""
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        label, x, y, w, h = line.split()
        cx, cy, width, height = map(float, (x, y, w, h))
        if (
            len(label) != 1
            or label not in "012345678"
            or not all(math.isfinite(v) for v in (cx, cy, width, height))
            or not 0 <= cx <= 1
            or not 0 <= cy <= 1
            or not 0 < width <= 1
            or not 0 < height <= 1
        ):
            raise ValueError("Invalid solder annotation")
        boxes.append((cx, cy, width, height))
    return boxes


def annotated_crop(
    rgb: np.ndarray,
    boxes: list[Box],
    side: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a crop around a defect or a random region of an unlabeled negative."""
    height, width = rgb.shape[:2]
    if boxes:
        cx, cy, bw, bh = boxes[int(rng.integers(len(boxes)))]
        extent = max(bw * width, bh * height)
        length = int(np.clip(extent * rng.uniform(2.0, 6.0), side, min(height, width)))
        x, y = np.array([cx * width, cy * height]) - length * rng.uniform(0.25, 0.75, 2)
    else:
        length = min(height, width, 2 * side)
        x, y = rng.random(2) * [width - length, height - length]
    left = int(np.clip(x, 0, width - length))
    top = int(np.clip(y, 0, height - length))
    region = rgb[top : top + length, left : left + length]
    crop = cv2.resize(region, (side, side), interpolation=cv2.INTER_AREA)
    target = np.zeros((side, side), dtype=np.uint8)
    for cx, cy, bw, bh in boxes:
        x0, x1 = ((cx + np.array([-0.5, 0.5]) * bw) * width - left) * side / length
        y0, y1 = ((cy + np.array([-0.5, 0.5]) * bh) * height - top) * side / length
        if x1 > 0 and y1 > 0 and x0 < side and y0 < side:
            target[max(0, int(y0)) : math.ceil(y1), max(0, int(x0)) : math.ceil(x1)] = 1
    return crop, target


def split_members(source: ZipFile, split: str) -> list[str]:
    """Check the publisher's group boundaries before decoding a single split."""
    if split not in SPLIT_COUNTS:
        raise ValueError("Unsupported solder split")
    groups: dict[str, str] = {}
    files = []
    with source.open("final_solder/split_manifest.csv") as manifest:
        for row in csv.DictReader(io.TextIOWrapper(manifest, encoding="utf-8")):
            key = row["group"]
            if not key or groups.setdefault(key, row["split"]) != row["split"]:
                raise ValueError("Supplemental group crosses partitions")
            if row["split"] == split:
                files.append(f"final_solder/images/{split}/{row['file']}")
    names = sorted(
        name
        for name in source.namelist()
        if name.startswith(f"final_solder/images/{split}/") and name.endswith(".jpg")
    )
    if (
        len(names) != SPLIT_COUNTS[split]
        or len(set(names)) != len(names)
        or names != sorted(files)
    ):
        raise ValueError("Unexpected supplemental split")
    return names


def samples(archive: Path, split: str) -> Iterator[tuple[str, np.ndarray, list[Box]]]:
    """Stream verified photos and boxes without running or extracting archive code."""
    with archive.open("rb") as stream:
        if (
            archive.stat().st_size != ARCHIVE_SIZE
            or hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_HASH
        ):
            raise ValueError("Incorrect supplemental training archive")
    with ZipFile(archive) as source:
        for name in split_members(source, split):
            label = name.replace("/images/", "/labels/", 1)[:-4] + ".txt"
            if (
                source.getinfo(name).file_size > 16 * 1024**2
                or source.getinfo(label).file_size > 65536
            ):
                raise ValueError("Oversized supplemental sample")
            boxes = parse_boxes(source.read(label).decode("utf-8"))
            with Image.open(io.BytesIO(source.read(name)), formats=["JPEG"]) as image:
                if image.width * image.height > 25_000_000:
                    raise ValueError("Oversized supplemental image")
                rgb = np.array(image.convert("RGB"))
            yield name, rgb, boxes


def training_samples(
    archive: Path, forbidden: set[str]
) -> Iterator[tuple[str, np.ndarray, list[Box]]]:
    """Read train labels only and reject exact decoded overlap with any VisA split."""
    for name, rgb, boxes in samples(archive, "train"):
        h, w = rgb.shape[:2]
        digest = hashlib.sha256(f"{w}x{h}:RGB:".encode() + rgb.tobytes()).hexdigest()
        if digest in forbidden:
            raise ValueError("Supplemental photo overlaps VisA")
        yield name, rgb, boxes


def training_crops(
    archive: Path, forbidden: set[str], side: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Prepare repeatable box-centered training pairs."""
    rng = np.random.default_rng(seed)
    return [
        annotated_crop(rgb, boxes, side, rng)
        for _, rgb, boxes in training_samples(archive, forbidden)
    ]
