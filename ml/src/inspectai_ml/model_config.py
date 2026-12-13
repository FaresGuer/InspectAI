"""Explicit reproducible M2 configuration without importing expensive models."""

import hashlib
import json
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Frozen feature extraction and memory-bank settings, selected before testing."""

    algorithm: str = "patchcore"
    image_size: int = 256
    coreset_ratio: float = 0.001
    num_neighbors: int = 9
    seed: int = 42
    batch_size: int = 8
    cpu_threads: int = 4
    alpha: float = 0.05

    def __post_init__(self) -> None:
        if self.algorithm not in {"feature_distance", "patchcore", "efficient_ad"}:
            raise ValueError(
                "Algorithm must be feature_distance, patchcore or efficient_ad"
            )
        for name, low, high in (
            ("image_size", 64, 1024),
            ("num_neighbors", 1, 64),
            ("seed", 0, 2**32 - 1),
            ("batch_size", 1, 64),
            ("cpu_threads", 1, 32),
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or not low <= value <= high
            ):
                raise ValueError(f"{name} must be an integer in [{low}, {high}]")
        if self.image_size % 32:
            raise ValueError("Image size must be divisible by 32")
        if self.algorithm == "efficient_ad" and (
            self.image_size != 256 or self.batch_size != 1
        ):
            raise ValueError("EfficientAD requires a 256 x 256 input and batch size 1")
        if not math.isfinite(self.coreset_ratio) or not 0 < self.coreset_ratio <= 1:
            raise ValueError("Coreset ratio must be in (0, 1]")
        if not math.isfinite(self.alpha) or not 0 < self.alpha < 1:
            raise ValueError("Alpha must be in (0, 1)")

    def transform_metadata(self) -> dict:
        """Describe exact transforms shared by training, calibration and inference."""
        metadata = {
            "height": self.image_size,
            "width": self.image_size,
            "resize": "Pillow bilinear stretch; no crop or EXIF rotation",
            "color": "RGB",
            "layout": "CHW",
            "dtype": "float32",
            "scale": "divide-by-255",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "output_map_resize": "bilinear; align_corners=False; source dimensions",
            "score_semantics": "feature distance, not a probability",
        }
        if self.algorithm == "efficient_ad":
            metadata["imagenet_normalization"] = "internal to Anomalib"
            metadata["score_semantics"] = "scaled squared feature discrepancy"
        return metadata


def model_identity(metadata: dict) -> str:
    """Bind a model version to its tensors, transforms, dataset and calibration."""
    payload = {
        key: metadata[key]
        for key in (
            "checkpoint_sha256",
            "config",
            "dataset_fingerprint",
            "image_calibration",
            "pixel_calibration",
        )
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
