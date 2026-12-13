"""Anomalib EfficientAD-S with explicit local weights and training inputs."""

import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import torch

from inspectai_ml.feature_models import anomalib_import_warnings, select_device
from inspectai_ml.model_config import ModelConfig

TEACHER_ARCHIVE_SHA256 = (
    "c09aeaa2b33f244b3261a5efdaeae8f8284a949470a4c5a526c61275fe62684a"
)


def sha256(path: Path) -> str:
    """Hash a local training resource without loading the whole file into RAM."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class EfficientAdScorer:
    """Fit or restore the EfficientAD-S networks behind the inference contract."""

    def __init__(self, config: ModelConfig, device: str) -> None:
        with anomalib_import_warnings():
            from anomalib.models.image.efficient_ad.torch_model import (
                EfficientAdModel,
                EfficientAdModelSize,
            )
        self.config = config
        self.device = select_device(device)
        torch.set_num_threads(config.cpu_threads)
        self.model = EfficientAdModel(model_size=EfficientAdModelSize.S).to(self.device)
        self.model.teacher.requires_grad_(False)
        self.model.eval()

    def load_teacher(self, archive: Path) -> str:
        """Verify the upstream archive and load its small teacher tensor state."""
        if sha256(archive) != TEACHER_ARCHIVE_SHA256:
            raise ValueError(
                "EfficientAD teacher archive SHA-256 differs from Anomalib"
            )
        with ZipFile(archive) as files:
            teacher = files.read(
                "efficientad_pretrained_weights/pretrained_teacher_small.pth"
            )
        state = torch.load(io.BytesIO(teacher), map_location="cpu", weights_only=True)
        self.model.teacher.load_state_dict(state, strict=True)
        return hashlib.sha256(teacher).hexdigest()

    @torch.inference_mode()
    def predict_raw(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict positive scaled feature discrepancies using Anomalib maps."""
        result = self.model(batch.to(self.device))
        return result.pred_score.reshape(len(batch)), result.anomaly_map

    def checkpoint(self) -> dict:
        """Capture network and normalization tensors for offline inference."""
        return {
            "model": {
                key: value.cpu() for key, value in self.model.state_dict().items()
            }
        }

    def restore(self, checkpoint: dict) -> None:
        """Restore a fitted network independent of the source training resources."""
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.eval()
