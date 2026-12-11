"""Display actual samples and annotations without any diagnostic prediction."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from inspectai_ml.dataset import safe_path
from inspectai_ml.preprocessing import preprocess


def contact_sheet(root: Path, samples: list[dict], *, count: int = 3) -> Image.Image:
    """Show original RGB, binary annotation and overlay for the first samples.

    Selection follows the caller's order. Overlays are ground-truth annotations,
    never model predictions. Display resizing is separate from source files.
    """
    if not 1 <= count <= 20 or not samples:
        raise ValueError("Choose 1..20 samples from a nonempty selection")
    selected = samples[:count]
    canvas = Image.new("RGB", (3 * 256, len(selected) * 288), "white")
    draw = ImageDraw.Draw(canvas)
    for index, sample in enumerate(selected):
        image, mask = preprocess(
            safe_path(root, sample["image"]),
            safe_path(root, sample["mask"]) if sample["mask"] else None,
        )
        rgb = (image.transpose(1, 2, 0) * 255).round().astype(np.uint8)
        overlay = rgb.copy()
        overlay[mask > 0] = (0.5 * overlay[mask > 0] + np.array([127.5, 0, 0])).astype(
            np.uint8
        )
        row = index * 288
        for column, content in enumerate(
            (rgb, np.repeat(mask[..., None] * 255, 3, 2), overlay)
        ):
            canvas.paste(Image.fromarray(content), (column * 256, row + 32))
        draw.text(
            (4, row + 4),
            f"{sample['split']}/{sample['label']}: {Path(sample['image']).name}",
            fill="black",
        )
    return canvas
