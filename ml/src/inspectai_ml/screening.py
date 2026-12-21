"""Reference-free, experimental visual screening for manual review."""

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from inspectai_ml.dataset import CATEGORIES, _read_image
from inspectai_ml.feature_models import select_device
from inspectai_ml.inference import Prediction
from inspectai_ml.model_config import model_identity
from inspectai_ml.screening_tiles import DINO, DINO_SIDE, VARIANTS, score_tiles

PROFILE = "synthetic-local-v1"
MIXED = "assembly-local-v2"
FRAME = "assembly-frame-v3"
FRAME_SIDE = 320
LONG_SIDE = 640


class UnusablePhoto(ValueError):
    """The uploaded photo lacks sufficient visible detail for screening."""


def resize_photo(rgb: np.ndarray) -> np.ndarray:
    """Preserve aspect ratio and cap the network's working resolution."""
    h, w = rgb.shape[:2]
    if min(h, w) < 128 or max(h, w) > 4 * min(h, w):
        raise UnusablePhoto("Show a closer view of one board with all edges visible.")
    scale = LONG_SIDE / max(h, w)
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    if gray.std() < 8 or cv2.Laplacian(gray, cv2.CV_32F).var() < 6:
        raise UnusablePhoto("Retake the photo in focus under even lighting.")
    return small


def _block(inputs: int, outputs: int, stride: int = 1, dilation: int = 1) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, dilation, dilation, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


class LocalDetector(nn.Module):
    """Predict local alterations from fine detail and wider spatial context."""

    def __init__(self, device: str, profile: str = PROFILE) -> None:
        super().__init__()
        if profile not in (PROFILE, MIXED):
            raise ValueError("Unknown screening profile")
        self.profile = profile
        self.device = select_device(device)
        self.detail = nn.Sequential(_block(3, 24, 2), _block(24, 24))
        self.context = nn.Sequential(
            _block(24, 40, 2),
            _block(40, 40),
            _block(40, 48, dilation=2),
            _block(48, 48, dilation=3),
            _block(48, 40),
        )
        self.head = nn.Sequential(_block(64, 24), nn.Conv2d(24, 1, 1))
        if profile == MIXED:
            # Normalize each image independently of the training batch's designs.
            for block in (*self.detail, *self.context, self.head[0]):
                block[1] = nn.GroupNorm(4, block[0].out_channels)
        self.to(self.device)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Accept NHWC byte images and emit one logit per two-pixel cell."""
        detail = self.detail(images.permute(0, 3, 1, 2).float() / 127.5 - 1)
        context = F.interpolate(self.context(detail), size=detail.shape[-2:])
        return self.head(torch.cat((detail, context), 1))[:, 0]


def _dense_head() -> nn.Sequential:
    return nn.Sequential(
        nn.BatchNorm2d(384),
        nn.Conv2d(384, 64, 1, bias=False),
        nn.BatchNorm2d(64),
        nn.SiLU(),
        nn.Dropout2d(0.15),
        _block(64, 32),
        nn.Conv2d(32, 1, 1),
    )


def _normalize(batch: torch.Tensor) -> torch.Tensor:
    rgb = batch.permute(0, 3, 1, 2).float() / 255
    mean = rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (rgb - mean) / std


class FrameDetector(nn.Module):
    """Score a whole photo with a frozen ResNet and a trainable dense head."""

    profile = FRAME

    def __init__(self, device: str, weights: dict | None = None) -> None:
        super().__init__()
        from torchvision.models import resnet18

        self.device = select_device(device)
        backbone = resnet18(weights=None)
        if weights is not None:
            backbone.load_state_dict(weights, strict=True)
        backbone.requires_grad_(False).eval()
        self.fine = nn.Sequential(*list(backbone.children())[:6])
        self.coarse = backbone.layer3
        self.head = _dense_head()
        self.to(self.device)

    @torch.no_grad()
    def features(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract fixed features at strides eight and sixteen."""
        fine = self.fine(_normalize(batch))
        return fine, self.coarse(fine)

    def classify(self, fine: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        """Predict logits on the finer grid from the two feature scales."""
        merged = torch.cat((fine, F.interpolate(coarse, scale_factor=2)), 1)
        return self.head(merged)[:, 0]

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Accept unnormalized square NHWC byte images."""
        return self.classify(*self.features(batch))


class DinoDetector(nn.Module):
    """Apply the same localization head to frozen DINOv2-S/14 patch tokens."""

    profile = DINO

    def __init__(self, device: str, variant: str) -> None:
        super().__init__()
        import timm

        if variant not in VARIANTS:
            raise ValueError("Unknown V4 inference variant")
        self.variant = variant
        self.device = select_device(device)
        self.backbone = (
            timm.create_model(
                "vit_small_patch14_dinov2",
                pretrained=False,
                num_classes=0,
                img_size=DINO_SIDE,
            )
            .requires_grad_(False)
            .eval()
        )
        self.head = _dense_head()
        self.to(self.device)

    @torch.no_grad()
    def features(self, batch: torch.Tensor) -> tuple[torch.Tensor]:
        """Discard the class token and restore the spatial feature grid."""
        tokens = self.backbone.forward_features(_normalize(batch))[:, 1:]
        grid = DINO_SIDE // 14
        return (tokens.transpose(1, 2).reshape(len(batch), 384, grid, grid),)

    def classify(self, features: torch.Tensor) -> torch.Tensor:
        """Predict a logit per patch."""
        return self.head(features)[:, 0]

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Score a batch of square RGB frames or tiles."""
        return self.classify(*self.features(batch))


@torch.inference_mode()
def score_photo(
    model: LocalDetector | FrameDetector | DinoDetector, rgb: np.ndarray
) -> tuple[float, np.ndarray]:
    """Pool the strongest responses and restore the source-space map."""
    small = resize_photo(rgb)
    if isinstance(model, DinoDetector):
        return score_tiles(model, rgb, small, [model.variant])[model.variant]
    if model.profile == FRAME:
        small = cv2.resize(rgb, (FRAME_SIDE, FRAME_SIDE), interpolation=cv2.INTER_AREA)
    batch = torch.from_numpy(small[None]).to(model.device)
    if model.profile == MIXED:
        pair = model(torch.cat((batch, batch.flip(2))))
        logits = (pair[:1] + pair[1:].flip(2)) / 2
    else:
        logits = model(batch)
    scores = F.softplus(logits)[0].cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Invalid screening output")
    scores = cv2.GaussianBlur(scores, (5, 5), 1.0)
    count = 4 if model.profile == FRAME else max(1, round(scores.size * 0.0002))
    score = float(np.partition(scores.ravel(), -count)[-count:].mean())
    return score, cv2.resize(scores, rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR)


class ScreeningEngine:
    """Load a versioned local detector without any design-specific reference."""

    def __init__(self, directory: Path, device: str = "auto") -> None:
        meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        path = directory / "model.pt"
        config = meta["config"]
        if (
            config["profile"] not in (PROFILE, MIXED, FRAME, DINO)
            or (config["profile"] == DINO and config.get("frame_side") != DINO_SIDE)
            or (config["profile"] == FRAME and config.get("frame_side") != FRAME_SIDE)
            or config["long_side"] != LONG_SIDE
            or not config["sources"]
            or not set(config["sources"]) <= set(CATEGORIES)
            or meta["model_id"] != model_identity(meta)
            or hashlib.sha256(path.read_bytes()).hexdigest()
            != meta["checkpoint_sha256"]
        ):
            raise ValueError("Invalid screening artifact")
        for field in ("image_calibration", "pixel_calibration"):
            cutoff = meta[field]["threshold"]
            if (
                not np.isfinite(cutoff)
                or cutoff <= 0
                or meta[field]["comparison"] != ">"
            ):
                raise ValueError("Invalid screening threshold")
        self.metadata = meta
        self.model: LocalDetector | FrameDetector | DinoDetector
        if config["profile"] == DINO:
            self.model = DinoDetector(device, config.get("variant", ""))
        elif config["profile"] == FRAME:
            self.model = FrameDetector(device)
        else:
            self.model = LocalDetector(device, config["profile"])
        self.model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)
        )
        self.model.eval()

    def predict(self, image_path: Path) -> Prediction:
        """Use threshold decisions only for offline metrics."""
        started = time.perf_counter()
        return self.predict_rgb(_read_image(image_path), started)

    def predict_rgb(self, rgb: np.ndarray, started: float | None = None) -> Prediction:
        """Score a decoded photo in its original coordinate system."""
        if started is None:
            started = time.perf_counter()
        score, evidence = score_photo(self.model, rgb)
        threshold = self.metadata["image_calibration"]["threshold"]
        pixel = self.metadata["pixel_calibration"]["threshold"]
        return Prediction(
            model_id=self.metadata["model_id"],
            anomaly_score=score,
            image_threshold=threshold,
            pixel_threshold=pixel,
            classification="anomalous" if score > threshold else "normal",
            anomaly_map=evidence,
            mask=evidence > pixel,
            latency_ms=(time.perf_counter() - started) * 1000,
            score_semantics="Experimental visual response, uncalibrated on new designs",
        )
