"""Small generated fixtures are synthetic, never substitutes for real VisA data."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> tuple[Path, list[dict[str, str]]]:
    root = tmp_path / "synthetic"
    records = []
    generator = np.random.default_rng(7)
    for split, label, count in (
        ("train", "normal", 10),
        ("test", "normal", 2),
        ("test", "anomaly", 2),
    ):
        for index in range(count):
            folder = "Normal" if label == "normal" else "Anomaly"
            # Numbering differs between train/test to avoid path collisions.
            name = f"{index + (100 if split == 'test' else 0):03d}"
            image = f"pcb1/Data/Images/{folder}/{name}.png"
            path = root / image
            path.parent.mkdir(parents=True, exist_ok=True)
            pixels = generator.integers(0, 256, (12, 16, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(path)
            mask = ""
            if label == "anomaly":
                mask = f"pcb1/Data/Masks/Anomaly/{name}.png"
                mask_path = root / mask
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                labels = np.zeros((12, 16), dtype=np.uint8)
                labels[3:6, 5:9] = 3  # Raw multiclass labels, not just 255.
                Image.fromarray(labels).save(mask_path)
            records.append(
                {
                    "object": "pcb1",
                    "split": split,
                    "label": label,
                    "image": image,
                    "mask": mask,
                }
            )
    return root, records
