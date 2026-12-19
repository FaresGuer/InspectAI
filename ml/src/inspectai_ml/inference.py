"""Reusable model loading and calibrated inference, independent of fitting."""

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from inspectai_ml.dataset import CATEGORIES
from inspectai_ml.feature_models import FeatureModel
from inspectai_ml.model_config import ModelConfig, model_identity
from inspectai_ml.model_input import ModelInput, prepare_input


@dataclass(frozen=True)
class Prediction:
    """Distance-based inspection evidence at the original image dimensions."""

    model_id: str
    anomaly_score: float
    image_threshold: float
    pixel_threshold: float
    classification: str
    anomaly_map: np.ndarray
    mask: np.ndarray
    latency_ms: float
    score_semantics: str = "feature distance, not a probability"
    region: np.ndarray | None = None

    def summary(self) -> dict:
        """Return JSON-compatible evidence without large arrays or diagnostic claims."""
        return {
            "model_id": self.model_id,
            "anomaly_score": self.anomaly_score,
            "image_threshold": self.image_threshold,
            "pixel_threshold": self.pixel_threshold,
            "classification": self.classification,
            "latency_ms": self.latency_ms,
            "width": self.mask.shape[1],
            "height": self.mask.shape[0],
            "above_threshold_pixels": int(self.mask.sum()),
            "score_semantics": self.score_semantics,
        }


class InferenceEngine:
    """Load a completed artifact once and infer without training or network access."""

    def __init__(self, directory: Path, device: str = "auto") -> None:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if (
            metadata.get("schema_version") != 1
            or metadata.get("status") != "calibrated"
        ):
            raise ValueError("Unsupported or incomplete model artifact")
        checkpoint_path = directory / "model.pt"
        digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        if digest != metadata["checkpoint_sha256"]:
            raise ValueError("Model checkpoint checksum mismatch")
        config = ModelConfig(**metadata["config"])
        category = metadata.get("category", "pcb1")
        if category not in CATEGORIES or (
            config.preprocessing != "full"
            and config.preprocessing.split("-")[0] != category
        ):
            raise ValueError("Model category and preprocessing profile disagree")
        if model_identity(metadata) != metadata["model_id"]:
            raise ValueError("Model configuration or calibration identity mismatch")
        if config.algorithm != metadata["algorithm"]:
            raise ValueError("Model algorithm metadata is inconsistent")
        if metadata["transforms"] != config.transform_metadata():
            raise ValueError("Saved transform contract is inconsistent")
        for key in ("image_calibration", "pixel_calibration"):
            calibration = metadata[key]
            threshold = calibration["threshold"]
            if (
                not np.isfinite(threshold)
                or threshold < 0
                or calibration["comparison"] != ">"
            ):
                raise ValueError("Invalid saved calibration contract")
        self.metadata = metadata
        if config.algorithm == "efficient_ad":
            from inspectai_ml.efficient_ad import EfficientAdScorer

            self.model = EfficientAdScorer(config, device)
        else:
            self.model = FeatureModel(config, device)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.model.restore(checkpoint)

    @torch.inference_mode()
    def predict(self, image_path: Path) -> Prediction:
        """Decode one image and return calibrated evidence at source resolution.

        Latency includes preprocessing, inference, map resizing and thresholding;
        it excludes model loading and writing visualization files.
        """
        if self.model.device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        prepared = prepare_input(
            image_path, self.model.config, getattr(self.model, "reference", None)
        )
        return self.predict_prepared(prepared, started)

    @torch.inference_mode()
    def predict_prepared(self, prepared: ModelInput, started: float) -> Prediction:
        """Score a registered input, including any automatic identification time."""
        score_tensor, maps = self.model.predict_raw(
            torch.from_numpy(prepared.pixels).unsqueeze(0)
        )
        anomaly_map, region = prepared.restore(maps)
        score = float(score_tensor[0].item())
        if (
            not np.isfinite(score)
            or score < 0
            or not np.isfinite(anomaly_map).all()
            or np.any(anomaly_map < 0)
        ):
            raise ValueError("Model returned invalid anomaly distances")
        image_threshold = self.metadata["image_calibration"]["threshold"]
        pixel_threshold = self.metadata["pixel_calibration"]["threshold"]
        mask = anomaly_map > pixel_threshold
        return Prediction(
            model_id=self.metadata["model_id"],
            anomaly_score=score,
            image_threshold=image_threshold,
            pixel_threshold=pixel_threshold,
            classification="anomalous" if score > image_threshold else "normal",
            anomaly_map=anomaly_map,
            mask=mask,
            region=region,
            latency_ms=(time.perf_counter() - started) * 1000,
            score_semantics=self.metadata["transforms"]["score_semantics"],
        )


def save_prediction(prediction: Prediction, image_path: Path, output: Path) -> dict:
    """Save raw distances, a binary mask and threshold-scaled visualizations.

    The display scale is fixed by validation: zero through twice the pixel
    threshold. Heatmap intensity is a display value, not anomaly probability.
    """
    import cv2

    if output.exists():
        raise ValueError("Prediction output exists; choose a new directory")
    output.mkdir(parents=True, exist_ok=False)
    scale = max(2 * prediction.pixel_threshold, float(np.finfo(np.float32).eps))
    intensity = (
        (np.clip(prediction.anomaly_map / scale, 0, 1) * 255).round().astype(np.uint8)
    )
    heatmap = cv2.cvtColor(
        cv2.applyColorMap(intensity, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB
    )
    with Image.open(image_path) as source:
        original = np.array(source.convert("RGB"))
    if prediction.region is not None:
        heatmap[~prediction.region] = original[~prediction.region]
        Image.fromarray(prediction.region.astype(np.uint8) * 255).save(
            output / "region.png"
        )
    overlay = cv2.addWeighted(original, 0.55, heatmap, 0.45, 0)
    np.save(output / "anomaly_map.npy", prediction.anomaly_map, allow_pickle=False)
    Image.fromarray(prediction.mask.astype(np.uint8) * 255).save(output / "mask.png")
    Image.fromarray(heatmap).save(output / "heatmap.png")
    Image.fromarray(overlay).save(output / "overlay.png")
    summary = dict(
        prediction.summary(),
        input_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
    )
    summary["visualization"] = {
        "scale_min": 0,
        "scale_max": scale,
        "overlay_opacity": 0.45,
    }
    (output / "prediction.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
