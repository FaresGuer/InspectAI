"""Fit EfficientAD using only pcb1 training data and local auxiliary inputs."""

import io
import random
import tarfile
import time
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

from inspectai_ml.calibration import calibrate_threshold
from inspectai_ml.efficient_ad import TEACHER_ARCHIVE_SHA256, EfficientAdScorer, sha256
from inspectai_ml.model_config import ModelConfig
from inspectai_ml.model_data import partition, read_manifest
from inspectai_ml.training import image_batches, save_calibrated_model

IMAGENETTE_ROOT = "imagenette2-160"


def read_penalty_images(archive: Path) -> list[bytes]:
    """Read only the training split's JPEGs without extracting any files."""
    images: dict[str, bytes] = {}
    total = 0
    with tarfile.open(archive, mode="r|gz") as source:
        for item in source:
            path = PurePosixPath(item.name)
            if (
                path.parts[:2] != (IMAGENETTE_ROOT, "train")
                or len(path.parts) != 4
                or ".." in path.parts
                or path.suffix.lower() not in {".jpg", ".jpeg"}
            ):
                continue
            if not item.isfile() or item.name in images or not 0 < item.size <= 2**20:
                raise ValueError(f"Invalid Imagenette training member: {item.name}")
            total += item.size
            if total > 200 * 2**20:
                raise ValueError("Imagenette archive exceeds the training byte budget")
            with source.extractfile(item) as data:
                images[item.name] = data.read()
    if len(images) != 9469:
        raise ValueError(
            f"Expected 9,469 Imagenette training images, found {len(images)}"
        )
    return [images[name] for name in sorted(images)]


@torch.no_grad()
def normalize_teacher(scorer: EfficientAdScorer, train: torch.Tensor) -> None:
    """Estimate teacher channel moments from pcb1 training images only."""
    total = 0
    channel_sum = 0
    channel_squares = 0
    for images in train.split(8):
        features = scorer.model.teacher(images.to(scorer.device).float() / 255)
        total += features.shape[0] * features.shape[2] * features.shape[3]
        channel_sum += features.sum(dim=(0, 2, 3), dtype=torch.float64)
        channel_squares += features.square().sum(dim=(0, 2, 3), dtype=torch.float64)
    mean = channel_sum / total
    std = (channel_squares / total - mean.square()).clamp_min(1e-12).sqrt()
    scorer.model.mean_std["mean"].copy_(mean[None, :, None, None])
    scorer.model.mean_std["std"].copy_(std[None, :, None, None])


@torch.no_grad()
def fit_map_scales(scorer: EfficientAdScorer, train: torch.Tensor) -> dict:
    """Estimate the two map ranges on training normals before calibration."""
    scorer.model.eval()
    samples = {"st": [], "ae": []}
    for images in train.split(4):
        maps = scorer.model.get_maps(images.to(scorer.device).float() / 255)
        for branch, score_map in zip(samples, maps, strict=True):
            samples[branch].append(score_map[..., ::4, ::4].flatten().cpu())
    ranges = {}
    for branch, parts in samples.items():
        scores = torch.cat(parts)
        low, high = torch.quantile(scores, torch.tensor([0.9, 0.995]))
        scale = (high - low).clamp_min(1e-8)
        # Preserve a zero origin. Omitting the two offsets shifts the sum by a constant.
        scorer.model.quantiles[f"qb_{branch}"].copy_(scale)
        ranges[branch] = float(scale)
    return ranges


def fit_efficient_ad(
    root: Path,
    manifest_path: Path,
    weights_path: Path,
    penalty_archive: Path,
    output: Path,
    config: ModelConfig,
    device: str,
    *,
    epochs: int,
) -> dict:
    """Train EfficientAD-S with its penalty loss and independent thresholds."""
    if not 1 <= epochs <= 100:
        raise ValueError("EfficientAD epochs must be in [1, 100]")
    if output.exists() or output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Choose a new model output directory outside the raw dataset")
    manifest = read_manifest(manifest_path)
    train = partition(manifest, "train")
    calibration = partition(manifest, "validation")
    calibrate_threshold([0.0] * len(calibration), alpha=config.alpha)
    torch.manual_seed(config.seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rng = random.Random(config.seed)
    scorer = EfficientAdScorer(config, device)
    teacher_sha = scorer.load_teacher(weights_path)
    penalty_sha = sha256(penalty_archive)
    penalty = read_penalty_images(penalty_archive)
    transform = v2.Compose(
        [
            v2.Resize((512, 512)),
            v2.RandomGrayscale(p=0.3),
            v2.CenterCrop((256, 256)),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )
    output.mkdir(parents=True, exist_ok=False)
    if scorer.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(scorer.device)
    started = time.perf_counter()
    cached = torch.cat(
        [
            (images * 255).round().to(torch.uint8)
            for images, _ in image_batches(root, train, config)
        ]
    )
    normalize_teacher(scorer, cached)
    scorer.model.train()
    scorer.model.teacher.eval()
    optimizer = torch.optim.Adam(
        [*scorer.model.student.parameters(), *scorer.model.ae.parameters()],
        lr=1e-4,
        weight_decay=1e-5,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=max(1, int(0.95 * epochs * len(train))),
        gamma=0.1,
    )
    losses = []
    for epoch in range(epochs):
        order = torch.randperm(len(cached)).tolist()
        loss_total = 0.0
        for index in order:
            inputs = cached[index : index + 1].to(scorer.device).float() / 255
            with Image.open(io.BytesIO(rng.choice(penalty)), formats=["JPEG"]) as image:
                if image.width * image.height > 1_000_000:
                    raise ValueError("Imagenette training image exceeds the size limit")
                auxiliary = (
                    transform(image.convert("RGB")).unsqueeze(0).to(scorer.device)
                )
            optimizer.zero_grad(set_to_none=True)
            loss = sum(scorer.model(inputs, batch_imagenet=auxiliary))
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_total += float(loss.detach())
        losses.append(loss_total / len(train))
        if not np.isfinite(losses[-1]):
            raise ValueError("EfficientAD loss is non-finite")
        print(
            f"EfficientAD epoch {epoch + 1}/{epochs} loss {losses[-1]:.6f}", flush=True
        )
    scales = fit_map_scales(scorer, cached)
    if scorer.device.type == "cuda":
        torch.cuda.synchronize(scorer.device)
    return save_calibrated_model(
        scorer,
        root,
        manifest,
        output,
        details={
            "backbone": "EfficientAD-S PDN",
            "pretrained_weights_sha256": teacher_sha,
            "teacher_archive_sha256": TEACHER_ARCHIVE_SHA256,
            "penalty_archive_sha256": penalty_sha,
            "penalty_dataset": "Imagenette 160px training split",
            "penalty_image_count": len(penalty),
            "epochs": epochs,
            "optimizer": "Adam",
            "learning_rate": 1e-4,
            "weight_decay": 1e-5,
            "epoch_mean_loss": losses,
            "map_ranges": scales,
            "fit_seconds": time.perf_counter() - started,
        },
    )
