"""Shared model input and source-space projection for fitting and inference."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from inspectai_ml.dataset import _read_image
from inspectai_ml.model_config import ModelConfig
from inspectai_ml.preprocessing import preprocess

if TYPE_CHECKING:
    from inspectai_ml.board import Registration
    from inspectai_ml.layout import Reference


@dataclass(frozen=True)
class ModelInput:
    """One CHW image with its original geometry."""

    pixels: np.ndarray
    shape: tuple[int, int]
    registration: "Registration | None" = None

    def restore(self, scores: torch.Tensor) -> tuple[np.ndarray, np.ndarray | None]:
        """Project a single 1x1xHxW model map back into the photograph."""
        if self.registration is not None:
            return self.registration.restore(scores[0, 0].cpu().numpy())
        restored = F.interpolate(
            scores, size=self.shape, mode="bilinear", align_corners=False
        )
        return restored[0, 0].cpu().numpy().astype(np.float32), None


def prepare_board(
    rgb: np.ndarray,
    config: ModelConfig,
    reference: "Reference | None" = None,
    registration: "Registration | None" = None,
) -> ModelInput:
    """Apply the registered board transform to a decoded RGB photograph."""
    from inspectai_ml.board import align_board

    if config.uses_reference:
        if reference is None or reference.profile != config.preprocessing:
            raise ValueError("Missing or mismatched PCB reference")
        aligned, registration = reference.align(rgb, registration)
    else:
        aligned, registration = align_board(
            rgb, correct_lighting=config.preprocessing == "pcb1-v2"
        )
    pixels = np.ascontiguousarray(aligned.transpose(2, 0, 1), dtype=np.float32)
    return ModelInput(pixels / 255, registration.shape, registration)


def prepare_input(
    path: Path, config: ModelConfig, reference: "Reference | None" = None
) -> ModelInput:
    """Apply only the transforms bound to this model version."""
    if config.preprocessing != "full":
        return prepare_board(_read_image(path), config, reference)
    pixels, _ = preprocess(path, size=(config.image_size, config.image_size))
    with Image.open(path) as image:
        return ModelInput(pixels, (image.height, image.width))
