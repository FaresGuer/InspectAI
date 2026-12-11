"""Explicit, model-independent RGB and binary-mask preprocessing."""

from pathlib import Path

import numpy as np
from PIL import Image

from inspectai_ml.dataset import DatasetError, _read_image


def preprocess(
    image_path: Path,
    mask_path: Path | None = None,
    *,
    size: tuple[int, int] = (256, 256),
) -> tuple[np.ndarray, np.ndarray]:
    """Return RGB float32 CHW in [0, 1] and a uint8 binary HW mask.

    ``size`` is (height, width). Images use bilinear interpolation and masks use
    nearest-neighbor. No augmentation, cropping, EXIF rotation, or fitted
    normalization is applied. Missing normal masks become zeros. Original files
    are never rewritten. Model-specific normalization belongs to M2.
    """
    if (
        len(size) != 2
        or any(not isinstance(value, int) or isinstance(value, bool) for value in size)
        or any(value < 1 or value > 4096 for value in size)
    ):
        raise DatasetError("Size must contain two integer dimensions in [1, 4096]")
    rgb = _read_image(image_path)
    binary = np.zeros(rgb.shape[:2], dtype=np.uint8)
    if mask_path is not None:
        labels = _read_image(mask_path, mask=True)
        if labels.shape != rgb.shape[:2]:
            raise DatasetError("Image and mask dimensions differ")
        binary = (labels > 0).astype(np.uint8)
    target = (size[1], size[0])
    resized_rgb = np.asarray(
        Image.fromarray(rgb).resize(target, resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    resized_mask = np.array(
        Image.fromarray(binary).resize(target, resample=Image.Resampling.NEAREST),
        dtype=np.uint8,
    )
    pixels = np.ascontiguousarray(resized_rgb.transpose(2, 0, 1) / np.float32(255))
    return pixels, resized_mask
