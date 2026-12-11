"""Image and mask geometry, interpolation, channels and annotation semantics."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inspectai_ml.dataset import DatasetError
from inspectai_ml.preprocessing import preprocess


def test_rgb_order_binary_mask_and_source_preservation(tmp_path: Path) -> None:
    image, mask = tmp_path / "image.png", tmp_path / "mask.png"
    Image.new("RGB", (4, 2), (255, 0, 127)).save(image)
    labels = np.array([[0, 1, 3, 0], [0, 0, 0, 0]], dtype=np.uint8)
    Image.fromarray(labels).save(mask)
    before = hashlib.sha256(image.read_bytes() + mask.read_bytes()).hexdigest()
    pixels, binary = preprocess(image, mask, size=(4, 8))

    assert pixels.shape == (3, 4, 8)
    assert pixels.dtype == np.float32
    assert pixels.flags.c_contiguous
    np.testing.assert_array_equal(pixels[0], 1)
    np.testing.assert_array_equal(pixels[1], 0)
    np.testing.assert_allclose(pixels[2], 127 / 255)
    assert binary.dtype == np.uint8
    np.testing.assert_array_equal(
        binary, np.repeat(np.repeat(labels > 0, 2, axis=0), 2, axis=1)
    )
    assert hashlib.sha256(image.read_bytes() + mask.read_bytes()).hexdigest() == before


def test_normal_image_gets_zero_mask_and_gray_converts_to_rgb(tmp_path: Path) -> None:
    image = tmp_path / "gray.png"
    Image.new("L", (8, 5), 128).save(image)
    pixels, mask = preprocess(image, size=(7, 9))
    assert pixels.shape == (3, 7, 9)
    assert mask.shape == (7, 9)
    assert not mask.any()
    np.testing.assert_array_equal(pixels[0], pixels[1])
    np.testing.assert_array_equal(pixels[1], pixels[2])


@pytest.mark.parametrize("size", [(0, 2), (2, 4097), (True, 2), (2.5, 2), (1,)])
def test_invalid_target_dimensions(tmp_path: Path, size: tuple[int, int]) -> None:
    with pytest.raises(DatasetError, match="Size"):
        preprocess(tmp_path / "unused.png", size=size)
