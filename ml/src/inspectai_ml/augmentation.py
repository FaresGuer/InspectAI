"""Deterministic camera simulation for pcb1 training normals only."""

from pathlib import Path

import cv2
import numpy as np
import torch

from inspectai_ml.dataset import _read_image
from inspectai_ml.model_config import ModelConfig
from inspectai_ml.model_data import checked_image
from inspectai_ml.model_input import prepare_board

CAMERA_RECIPE = {
    "version": "camera-v1",
    "scale": [0.34, 0.9],
    "gain": [0.65, 1.05],
    "gamma": [0.85, 1.25],
    "contrast": [0.88, 1.12],
    "channel_gain": [0.94, 1.06],
    "jpeg_quality": [68, 96],
}


def camera_view(rgb: np.ndarray, *, seed: int, digest: str) -> np.ndarray:
    """Simulate resolution, exposure, tone, white balance and JPEG variation."""
    rng = np.random.default_rng([seed, int(digest[:16], 16)])
    scale = rng.uniform(*CAMERA_RECIPE["scale"])
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    exposure = rng.uniform(*CAMERA_RECIPE["gain"])
    gamma = rng.uniform(*CAMERA_RECIPE["gamma"])
    contrast = rng.uniform(*CAMERA_RECIPE["contrast"])
    balance = rng.uniform(*CAMERA_RECIPE["channel_gain"], size=3)
    levels = np.linspace(0, 1, 256)[:, None] ** gamma
    levels = ((levels - 0.5) * contrast + 0.5) * exposure * balance
    lut = (levels.clip(0, 1) * 255).round().astype(np.uint8)
    adjusted = cv2.LUT(small, lut[None])
    quality = rng.integers(*CAMERA_RECIPE["jpeg_quality"], endpoint=True)
    ok, encoded = cv2.imencode(
        ".jpg",
        cv2.cvtColor(adjusted, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, int(quality)],
    )
    if not ok:
        raise ValueError("Could not encode simulated camera view")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR_RGB)


def camera_batch(root: Path, samples: list[dict], config: ModelConfig) -> torch.Tensor:
    """Produce one extra view per training sample, never for calibration."""
    if config.preprocessing != "pcb1-v2" or any(
        s["split"] != "train" or s["label"] != "normal" for s in samples
    ):
        raise ValueError("Camera augmentation requires pcb1-v2 training normals")
    views = []
    for sample in samples:
        rgb = _read_image(checked_image(root, sample))
        view = camera_view(rgb, seed=config.seed, digest=sample["image_sha256"])
        views.append(prepare_board(view, config).pixels)
    return torch.from_numpy(np.stack(views))
